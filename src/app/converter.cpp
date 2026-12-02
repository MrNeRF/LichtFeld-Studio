/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/converter.hpp"
#include "app/converter_output_paths.hpp"
#include "app/converter_overwrite.hpp"
#include "app/headless_run_coordinator.hpp"
#include "app/terminal_progress_bar.hpp"
#include "asog_motion_conversion.hpp"
#include "core/argument_parser.hpp"
#include "core/checkpoint_format.hpp"
#include "core/error.hpp"
#include "core/file_extensions.hpp"
#include "core/logger.hpp"
#include "core/mesh_data.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/provenance.hpp"
#include "core/splat_data.hpp"
#include "core/splat_data_transform.hpp"
#include "io/atomic_output.hpp"
#include "io/collision_export.hpp"
#include "io/exporter.hpp"
#include "io/formats/asog_motion.hpp"
#include "io/formats/rad.hpp"
#include "io/formats/ssog.hpp"
#include "io/loader.hpp"
#include "io/ply_to_rad_lod.hpp"
#include "io/project_document.hpp"
#include "io/project_operations.hpp"
#include "rendering/mesh2splat.hpp"
#include "training/components/temporal_motion_state.hpp"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <format>
#include <fstream>
#include <iostream>
#include <istream>
#include <nlohmann/json.hpp>
#include <optional>
#include <print>
#include <tbb/blocked_range.h>
#include <tbb/parallel_reduce.h>

namespace lfs::app {

    using namespace lfs::core;

    namespace {
        bool prepare_conversion_motion(SplatData& model, const param::ConvertParameters& params) {
            const auto format = params.format;
            const bool to_asog = format == param::OutputFormat::ASOG && params.motion_tolerance.has_value();
            if (!model.has_temporal_motion() ||
                (!to_asog && format != param::OutputFormat::TRIGSBIN && format != param::OutputFormat::PLY))
                return true;
            const auto& original = *model.temporal_rows;
            const auto needs_conversion = [&](const auto& row) {
                return row[2] == (to_asog ? 0.0 : axial_quartic_motion_tag);
            };
            const auto& timeline = model.playback_timeline;
            const bool flatten_cutoff = format == param::OutputFormat::PLY && timeline &&
                                        params.opacity_tolerance && !timeline->audio &&
                                        timeline->opacity_cutoff <= *params.opacity_tolerance &&
                                        std::ranges::all_of(timeline->groups, [&](const auto& group) {
                                            if (group.clip < 0)
                                                return true;
                                            const auto& clip = timeline->clips.at(group.clip);
                                            return clip.active_start <= 0 && clip.active_end >= timeline->frames &&
                                                   !clip.fade_in && !clip.fade_out;
                                        });
            // These are wire-format constraints. The normal writers own the
            // errors and still enforce them for GUI and scripting callers.
            if (timeline && ((format == param::OutputFormat::PLY && timeline->requires_clip_playback() && !flatten_cutoff) ||
                             (format == param::OutputFormat::TRIGSBIN &&
                              (timeline->audio || timeline->requires_extended_clip_boundaries()))))
                return true;
            const auto omit_cutoff = [&] {
                if (!flatten_cutoff)
                    return;
                std::println("  PLY opacity cutoff approximation: alpha error bounded by {:.6g}", timeline->opacity_cutoff);
                model.playback_timeline.reset();
            };
            if (!std::ranges::any_of(original, needs_conversion)) {
                omit_cutoff();
                return true;
            }
            const double budget = params.motion_tolerance.value_or(1e-6);
            const auto bounds = *model.temporal_time_range;
            const auto means = model.means_raw().cpu().contiguous();
            const auto deleted = model.has_deleted_mask() ? model.deleted().cpu().contiguous() : Tensor{};
            const auto* positions = means.ptr<float>();
            const auto* mask = deleted.is_valid() ? deleted.ptr<bool>() : nullptr;
            const double cutoff = timeline && !flatten_cutoff ? timeline->opacity_cutoff : 0;
            const double radius_factor = cutoff > 0 ? std::sqrt(-2 * std::log(cutoff)) : INFINITY;
            auto converted = std::make_shared<std::vector<TemporalSplatRow>>(original);
            size_t prepared = 0;
            double maximum_error = 0;
            const auto convert_group = [&](size_t count, double first, double last, double time_origin) {
                struct Check {
                    size_t bad = SIZE_MAX;
                    double error = 0;
                    double maximum = 0;
                };
                const auto check = tbb::parallel_reduce(
                    tbb::blocked_range<size_t>(prepared, prepared + count, 512), Check{},
                    [&](const tbb::blocked_range<size_t>& indices, Check result) {
                        for (size_t row_index = indices.begin(); row_index != indices.end(); ++row_index) {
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
                            if (error > budget) {
                                result.bad = row_index;
                                result.error = error;
                                return result;
                            }
                            result.maximum = std::max(result.maximum, error);
                            (*converted)[row_index] = fitted;
                        }
                        return result;
                    },
                    [](Check a, Check b) {
                        auto first_failure = a.bad < b.bad ? a : b;
                        first_failure.maximum = std::max(a.maximum, b.maximum);
                        return first_failure;
                    });
                if (check.bad != SIZE_MAX) {
                    std::println(stderr, "  Error: Gaussian {} has sampled position error {:.6g}, above the {:.6g} scene-unit limit",
                                 check.bad, check.error, budget);
                    return false;
                }
                prepared += count;
                maximum_error = std::max(maximum_error, check.maximum);
                return true;
            };
            if (timeline) {
                for (const auto& group : timeline->groups) {
                    if (group.clip < 0) {
                        if (!convert_group(group.rows, bounds.first_seconds, bounds.last_seconds, bounds.first_seconds))
                            return false;
                    } else {
                        const auto& clip = timeline->clips.at(group.clip);
                        if (!convert_group(group.rows, std::max(bounds.first_seconds, clip.active_start / timeline->fps),
                                           std::min(bounds.last_seconds, clip.active_end / timeline->fps),
                                           format == param::OutputFormat::TRIGSBIN ? bounds.first_seconds + clip.local_origin / timeline->fps : 0))
                            return false;
                    }
                }
            } else if (!convert_group(model.size(), bounds.first_seconds, bounds.last_seconds,
                                      format == param::OutputFormat::TRIGSBIN ? bounds.first_seconds : 0)) {
                return false;
            }
            model.temporal_rows = std::move(converted);
            omit_cutoff();
            std::println("  Maximum sampled motion error{}: {:.6g} scene units (limit {:.6g})",
                         to_asog ? " before ASOG compression" : "", maximum_error, budget);
            return true;
        }

        constexpr const char* CONVERT_EXTENSIONS[] = {".trigsbin", ".asog", ".ply", ".sog", ".ssog", ".spz", ".usd", ".usda", ".usdc", ".usdz", ".resume", ".rad", ".licht"};
        constexpr const char* MESH_EXTENSIONS[] = {".obj", ".fbx", ".gltf", ".glb", ".stl", ".dae", ".3ds", ".mesh", ".ply"};

        struct OutputTarget {
            param::OutputFormat format;
            std::filesystem::path path;
        };

        void truncateSHDegree(SplatData& splat, const int degree) {
            if (degree < 0)
                return;
            splat.set_sh_degree(degree);
        }

        template <size_t N>
        std::vector<std::filesystem::path> getInputFiles(const std::filesystem::path& path, const char* const (&valid_extensions)[N]) {
            std::vector<std::filesystem::path> files;
            if (&valid_extensions[0] == &CONVERT_EXTENSIONS[0] && lfs::io::is_ssog_path(path))
                return {path};
            if (lfs::core::native_fs::is_directory(path)) {
                for (const auto& entry : lfs::core::native_fs::directory_iterator(path)) {
                    if (&valid_extensions[0] == &CONVERT_EXTENSIONS[0] && lfs::io::is_ssog_path(entry.path())) {
                        files.push_back(lfs::core::native_fs::entry_path(path, entry.path()));
                        continue;
                    }
                    if (!lfs::core::native_fs::entry_is_regular_file(path, entry))
                        continue;
                    auto ext = lfs::core::path_to_utf8(entry.path().extension());
                    std::transform(ext.begin(), ext.end(), ext.begin(), [](const unsigned char c) {
                        return static_cast<char>(std::tolower(c));
                    });
                    for (const auto* valid : valid_extensions) {
                        if (ext == valid) {
                            files.push_back(lfs::core::native_fs::entry_path(path, entry.path()));
                            break;
                        }
                    }
                }
            } else {
                files.push_back(path);
            }
            return files;
        }

        std::uint32_t radChunkSizeForMode(const param::RadExportMode mode) {
            return mode == param::RadExportMode::Stream
                       ? lfs::io::kRadStreamableChunkSplats
                       : lfs::io::kRadNativeChunkSplats;
        }

        std::vector<OutputTarget> generateMesh2SplatOutputs(
            const std::filesystem::path& input,
            const param::Mesh2SplatParameters& params) {
            std::vector<OutputTarget> targets;
            targets.reserve(params.formats.size());
            const bool multi_format = params.formats.size() > 1;
            for (const auto format : params.formats) {
                targets.push_back({
                    .format = format,
                    .path = generate_converter_output_path(input, params.output_path, format, "_splat", multi_format),
                });
            }
            return targets;
        }

        using ConvertProgressBar = TerminalProgressBar;

        template <typename Parameters>
        lfs::io::SsogSaveOptions ssogOptions(const Parameters& p) {
            lfs::io::SsogSaveOptions o;
            o.lod_levels = p.lod_levels;
            o.lod_ratio = p.lod_ratio;
            o.chunk_count_k = p.lod_chunk_count;
            o.chunk_extent = p.lod_chunk_extent;
            o.chunk_min_k = p.lod_chunk_min;
            return o;
        }

        lfs::io::Result<void> saveSplat(
            const SplatData& splat,
            const std::filesystem::path& output,
            const param::OutputFormat format,
            const int sog_iterations,
            const param::RadExportMode rad_export_mode,
            const int spz_version,
            const core::ProvenanceStamp& provenance,
            lfs::io::SsogSaveOptions ssog,
            const lfs::io::ExportProgressCallback& progress = nullptr, std::optional<double> output_fps = {}) {
            switch (format) {
            case param::OutputFormat::TRIGSBIN:
                return lfs::io::save_trigsbin(splat, output, output_fps, progress);
            case param::OutputFormat::ASOG:
                return lfs::io::save_asog(splat, output, output_fps, progress);
            case param::OutputFormat::PLY:
                return lfs::io::save_ply(splat, {.output_path = output, .binary = true, .progress_callback = progress, .provenance = provenance});
            case param::OutputFormat::SSOG:
                ssog.output_path = output;
                ssog.kmeans_iterations = sog_iterations;
                ssog.provenance = provenance;
                ssog.progress_callback = progress;
                return lfs::io::save_ssog(splat, ssog);
            case param::OutputFormat::SOG:
                return lfs::io::save_sog(splat, {.output_path = output, .kmeans_iterations = sog_iterations, .progress_callback = progress, .provenance = provenance});
            case param::OutputFormat::SPZ:
                return lfs::io::save_spz(splat, {.output_path = output, .version = spz_version, .progress_callback = progress, .provenance = provenance});
            case param::OutputFormat::GLB:
                return lfs::io::save_spz(splat, {.output_path = output, .progress_callback = progress, .provenance = provenance, .glb = true});
            case param::OutputFormat::HTML:
                return lfs::io::export_html(splat, {.output_path = output, .kmeans_iterations = sog_iterations, .progress_callback = progress, .provenance = provenance});
            case param::OutputFormat::USD:
            case param::OutputFormat::USDA:
            case param::OutputFormat::USDC:
                return lfs::io::save_usd(splat, {.output_path = output, .progress_callback = progress, .provenance = provenance});
            case param::OutputFormat::RAD:
                return lfs::io::save_rad(splat, {
                                                    .output_path = output,
                                                    .chunk_size = radChunkSizeForMode(rad_export_mode),
                                                    .progress_callback = progress,
                                                    .provenance = provenance,
                                                });
            case param::OutputFormat::LICHT:
                return std::unexpected(lfs::io::make_error(
                    lfs::io::ErrorCode::UNSUPPORTED_FORMAT,
                    "Project .licht conversion must use the project conversion path",
                    output));
            }
            return lfs::io::save_ply(splat, {.output_path = output, .binary = true, .progress_callback = progress, .provenance = provenance});
        }

        bool isPlyExtension(const std::filesystem::path& path) {
            auto ext = lfs::core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), [](const unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return ext == ".ply";
        }

        bool isRadExtension(const std::filesystem::path& path) {
            auto ext = lfs::core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), [](const unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return ext == ".rad";
        }

        bool isResumeExtension(const std::filesystem::path& path) {
            auto ext = lfs::core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), [](const unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return ext == ".resume";
        }

        bool isLichtExtension(const std::filesystem::path& path) {
            auto ext = lfs::core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), [](const unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return ext == ".licht";
        }

        void fill_stamp_from_checkpoint_stream(
            core::ProvenanceStamp& stamp,
            const lfs::io::project::LazyChunkValue& checkpoint) {
            (void)checkpoint.visit_stream(
                [&](std::istream& stream, const std::uint64_t bytes) -> lfs::Result<void> {
                    if (const auto header = core::load_checkpoint_header(stream, bytes)) {
                        if (header->iteration >= 0)
                            stamp.iteration = header->iteration;
                    }
                    return {};
                });
            (void)checkpoint.visit_stream(
                [&](std::istream& stream, const std::uint64_t bytes) -> lfs::Result<void> {
                    if (const auto ckpt_params = core::load_checkpoint_params(stream, bytes)) {
                        const auto strategy = param::canonical_strategy_name(
                            ckpt_params->optimization.strategy);
                        if (!strategy.empty())
                            stamp.strategy = std::string(strategy);
                    }
                    return {};
                });
        }

        [[nodiscard]] core::ProvenanceStamp make_convert_provenance(
            const bool include_identifying,
            const std::filesystem::path& input = {}) {
            if (!include_identifying)
                return core::make_minimal_provenance_stamp();

            auto stamp = core::make_provenance_stamp();
            if (isResumeExtension(input)) {
                // Splat payload is already loaded by the convert path; peek the
                // same .resume file only for iteration/strategy (header + params).
                if (const auto header = core::load_checkpoint_header(input)) {
                    if (header->iteration >= 0)
                        stamp.iteration = header->iteration;
                }
                if (const auto ckpt_params = core::load_checkpoint_params(input)) {
                    const auto strategy = param::canonical_strategy_name(
                        ckpt_params->optimization.strategy);
                    if (!strategy.empty())
                        stamp.strategy = std::string(strategy);
                }
            } else if (isLichtExtension(input)) {
                // Cheap peek: header + params from the embedded CKPT stream.
                lfs::io::project::ProjectDocumentOpenOptions options;
                options.defer_geometry_payloads = true;
                if (auto document = lfs::io::project::ProjectDocument::open(input, options)) {
                    // Training facts only describe an export made of the bound checkpoint alone.
                    const auto bound = document->bound_checkpoint_uuid();
                    const auto nodes = document->scene_graph().nodes();
                    const bool checkpoint_only =
                        nodes && std::ranges::count_if(*nodes, [](const auto& node) {
                                     return node.type == "splat" && node.payload.has_value();
                                 }) == 1;
                    if (bound && *bound && checkpoint_only) {
                        if (const auto* checkpoint = document->find_checkpoint(**bound)) {
                            fill_stamp_from_checkpoint_stream(stamp, *checkpoint);
                        }
                    }
                }
            }
            return stamp;
        }

        // .licht inputs share the closed-project export materialization, so
        // every output format uses the same materialization as export_project_as.
        bool loadSplatFromLichtProject(
            const std::filesystem::path& input,
            const param::OutputFormat format,
            std::shared_ptr<SplatData>& splat) {
            auto scene = lfs::io::project::load_project_splats(
                input, format == param::OutputFormat::RAD, {},
                (format == param::OutputFormat::PLY || format == param::OutputFormat::TRIGSBIN || format == param::OutputFormat::ASOG)
                    ? io::project::ProjectSplatMotion::Preserve
                    : io::project::ProjectSplatMotion::Reject);
            if (!scene) {
                LOG_ERROR("Failed to load project splats: {}",
                          lfs::format_for_developer(scene.error()));
                std::println(stderr, "  Error: {}", scene.error().user_message());
                return false;
            }
            if (scene->node_count > 1)
                std::println("  Merged {} visible splat nodes", scene->node_count);
            splat = std::move(scene->splats);
            return true;
        }

        // RAD LOD -> RAD LOD can preserve node order and tree links while
        // re-encoding only the file chunk profile selected by the caller.
        bool rechunkRadFile(
            const std::filesystem::path& input,
            const std::filesystem::path& output,
            const std::uint32_t target_chunk_size,
            const core::ProvenanceStamp& provenance) {
            std::println("Re-chunking RAD LOD: {} -> {} ({}-splat chunks)",
                         path_to_utf8(input), path_to_utf8(output), target_chunk_size);

            ConvertProgressBar bar;
            const auto result = lfs::io::rechunk_rad_lod(
                input, output, target_chunk_size, [&bar](const float progress) {
                    return bar.report(progress, "re-chunk");
                },
                provenance);
            if (!result) {
                bar.abort();
                LOG_ERROR("RAD re-chunk failed: {}", result.error().format());
                std::println(stderr, "  Error: {}", result.error().message);
                return false;
            }
            if (const auto sidecar = lfs::io::build_rad_meta_sidecar(output); !sidecar) {
                bar.abort();
                LOG_ERROR("Sidecar build failed: {}", sidecar.error().format());
                std::println(stderr, "  Error: {}", sidecar.error().message);
                return false;
            }
            bar.complete();
            std::println("  Done");
            return true;
        }

        // Streaming path for PLYs where the monolithic in-memory LOD build is
        // the wrong tool: above one bucket of splats the bucketed converter is
        // much faster (parallel subtrees, small merge neighborhoods), and it
        // is mandatory once the workset would not fit in RAM.
        bool shouldStreamLodConvert(const std::filesystem::path& input) {
            const auto info = lfs::io::probe_ply_gaussians(input);
            if (!info) {
                return false;
            }
            if (info->vertex_count > lfs::io::PlyToRadLodOptions{}.target_bucket_splats) {
                return true;
            }
            const int rest_coeffs =
                info->sh_degree > 0 ? (info->sh_degree + 1) * (info->sh_degree + 1) - 1 : 0;
            // Full load + Bhattacharyya workset at 1.5x capacity, per splat.
            const std::uint64_t per_splat = 360 + static_cast<std::uint64_t>(rest_coeffs) * 40;
            const std::uint64_t estimated = info->vertex_count * per_splat;
            std::uint64_t budget = 8ull << 30;
#ifndef _WIN32
            std::ifstream meminfo(lfs::core::native_fs::native_path("/proc/meminfo"));
            std::string line;
            while (std::getline(meminfo, line)) {
                if (line.starts_with("MemAvailable:")) {
                    std::uint64_t kb = 0;
                    std::sscanf(line.c_str(), "MemAvailable: %lu kB", &kb);
                    budget = kb * 1024;
                    break;
                }
            }
#endif
            return estimated > budget * 7 / 10;
        }

        bool streamLodConvertFile(
            const std::filesystem::path& input,
            const std::filesystem::path& output,
            const param::ConvertParameters& params) {
            std::println("Converting (out-of-core LOD): {} -> {}",
                         path_to_utf8(input), path_to_utf8(output));

            ConvertProgressBar bar;
            lfs::io::PlyToRadLodOptions options;
            options.tiles_x = params.tiles_x;
            options.tiles_y = params.tiles_y;
            options.chunk_size = radChunkSizeForMode(params.rad_export_mode);
            options.builder = params.lod_builder == param::LodBuilder::OCTREE
                                  ? lfs::io::LodBuilder::kOctree
                                  : lfs::io::LodBuilder::kBhatt;
            options.progress = [&bar](const float progress, const std::string& stage) {
                return bar.report(progress, stage);
            };
            options.provenance = make_convert_provenance(params.include_provenance, input);

            const auto result = lfs::io::convert_ply_to_rad_lod(input, output, options);
            if (!result) {
                bar.abort();
                LOG_ERROR("Streaming LOD conversion failed: {}", result.error().format());
                std::println(stderr, "  Error: {}", result.error().message);
                return false;
            }
            bar.complete();
            std::println("  Done");
            return true;
        }

        bool saveSampledSequence(const SplatData& model, const std::filesystem::path& output, const double fps,
                                 const core::ProvenanceStamp& provenance) {
            if (!model.has_temporal_motion()) {
                std::println(stderr, "  Error: input has no temporal motion");
                return false;
            }
            const auto range = *model.temporal_time_range;
            const double steps = std::floor((range.last_seconds - range.first_seconds) * fps + 1e-8);
            if (!range.valid() || !std::isfinite(steps) || steps >= 1000000) {
                std::println(stderr, "  Error: capture interval at {} FPS exceeds the six-digit frame range", fps);
                return false;
            }
            if (const auto parent = io::ensure_output_parent_directory(output); !parent) {
                std::println(stderr, "  Error: {}", parent.error().message);
                return false;
            }
            const auto staging = io::make_atomic_temp_output_path(output);
            std::error_code ec;
            if (!core::native_fs::create_directory(staging, ec)) {
                std::println(stderr, "  Error creating sequence staging directory '{}': {}", path_to_utf8(staging), ec.message());
                return false;
            }
            struct Cleanup {
                const std::filesystem::path& directory;
                ~Cleanup() {
                    std::error_code ignored;
                    core::native_fs::remove_all(directory, ignored);
                }
            } cleanup{staging};

            const auto count = static_cast<size_t>(steps) + 1;
            auto host = Tensor::empty({model.size(), training::temporal_motion_words}, Device::CPU, DataType::Int32);
            training::pack_temporal_motion_rows(model, host.ptr<std::int32_t>());
            const auto motion = host.cuda();
            host = {};
            const auto means = model.means_raw().cuda();
            const auto rotations = model.rotation_raw().cuda();
            const auto logits = model.opacity_raw().cuda();
            const auto device = model.means_raw().device();
            nlohmann::json frames = nlohmann::json::array();
            for (size_t i = 0; i < count; ++i) {
                const double time = std::min(range.last_seconds, range.first_seconds + static_cast<double>(i) / fps);
                std::vector<training::TemporalRasterRange> ranges;
                if (model.playback_timeline)
                    training::append_playback_ranges(ranges, model.size(), model.playback_timeline.get(), time);
                auto pose = training::deform_temporal_tensors(means, rotations, logits, {.motion = motion, .seconds = time}, nullptr, {}, ranges);
                auto frame = model.render_pose(pose.means.to(device), pose.rotations.to(device), pose.logits.to(device));
                const auto name = std::format("frame_{:06}.ply", i);
                if (auto result = io::save_ply(frame, {.output_path = staging / name, .binary = true, .provenance = provenance}); !result) {
                    std::println(stderr, "  Error writing {}: {}", name, result.error().message);
                    return false;
                }
                frames.push_back(name);
            }
            std::ofstream manifest(lfs::core::native_fs::native_path(staging / "sequence.json"), std::ios::binary);
            manifest << nlohmann::json{{"type", "lichtfeld.splat_sequence"}, {"version", 1}, {"fps", fps}, {"frames", std::move(frames)}}.dump();
            manifest.close();
            if (!manifest || core::native_fs::exists(output)) {
                std::println(stderr, "  Error: cannot publish sequence to '{}'", path_to_utf8(output));
                return false;
            }
            core::native_fs::rename(staging, output, ec);
            if (ec) {
                std::println(stderr, "  Error publishing '{}': {}", path_to_utf8(output), ec.message());
                return false;
            }
            std::println("  Saved {} frames at {} FPS", count, fps);
            return true;
        }

        bool convertFile(
            const std::filesystem::path& input,
            const std::filesystem::path& output,
            const param::ConvertParameters& params, bool replace_existing) {

            if (params.format == param::OutputFormat::LICHT) {
                if ((!isPlyExtension(input) && !core::has_extension(input, ".trigsbin") && !core::has_extension(input, ".asog")) || params.sh_degree >= 0) {
                    std::println(stderr, "  Error: project creation requires PLY, TRiGS or Animated SOG input with its original SH degree");
                    return false;
                }
                auto result = io::project::create_splat_project(input, output, replace_existing, params.include_provenance);
                if (!result)
                    std::println(stderr, "  Error: {}", result.error().user_message());
                return result.has_value();
            }
            const bool tiled = params.tiles_x > 1 || params.tiles_y > 1;
            if (tiled && (params.format != param::OutputFormat::RAD || !isPlyExtension(input))) {
                LOG_ERROR("--tiles requires a PLY input and RAD output: {}", path_to_utf8(input));
                std::println(stderr, "  Error: --tiles requires a PLY input and RAD output");
                return false;
            }

            if (params.format == param::OutputFormat::RAD && isRadExtension(input)) {
                const auto lod_chunk_size = lfs::io::rad_lod_file_chunk_size(input);
                if (!lod_chunk_size) {
                    LOG_ERROR("RAD probe failed: {}", lod_chunk_size.error());
                    std::println(stderr, "  Error: {}", lod_chunk_size.error());
                    return false;
                }
                if (*lod_chunk_size) {
                    return rechunkRadFile(input, output, radChunkSizeForMode(params.rad_export_mode),
                                          make_convert_provenance(params.include_provenance, input));
                }
            }

            // An explicit non-default builder always takes the bucketed
            // converter; the monolithic in-memory path is bhatt-only.
            if (params.format == param::OutputFormat::RAD && isPlyExtension(input) &&
                (tiled || params.lod_builder != param::LodBuilder::BHATT ||
                 shouldStreamLodConvert(input))) {
                return streamLodConvertFile(input, output, params);
            }

            std::println("Converting: {} -> {}", path_to_utf8(input), path_to_utf8(output));

            std::shared_ptr<SplatData> splat;
            if (isLichtExtension(input)) {
                if (!loadSplatFromLichtProject(input, params.format, splat)) {
                    return false;
                }
            } else {
                const auto loader = lfs::io::Loader::create();
                auto load_result = loader->load(input, {.full_detail = true});
                if (!load_result) {
                    LOG_ERROR("Load failed: {}", load_result.error().format());
                    std::println(stderr, "  Error: {}", load_result.error().message);
                    return false;
                }

                auto* splat_ptr = std::get_if<std::shared_ptr<SplatData>>(&load_result->data);
                if (!splat_ptr || !*splat_ptr) {
                    LOG_ERROR("Not a splat file: {}", path_to_utf8(input));
                    std::println(stderr, "  Error: not a splat file");
                    return false;
                }

                splat = std::move(*splat_ptr);
            }
            if (params.format != param::OutputFormat::RAD && splat->lod_tree && splat->lod_tree->has_tree()) {
                auto leaves = lfs::core::extract_lod_leaves(*splat);
                if (!leaves) {
                    std::println(stderr, "  Error: {}", leaves.error().user_message());
                    return false;
                }
                splat = std::make_shared<SplatData>(std::move(*leaves));
            }
            if (auto without_noise = lfs::core::without_noise_infill(*splat))
                splat = std::make_shared<SplatData>(std::move(*without_noise));
            std::println("  Loaded {} gaussians, SH degree {}", splat->size(), splat->get_max_sh_degree());

            if (params.sh_degree >= 0 && params.sh_degree != splat->get_max_sh_degree()) {
                truncateSHDegree(*splat, params.sh_degree);
                std::println("  Set SH degree {}", params.sh_degree);
            }

            if (params.sequence_fps)
                return saveSampledSequence(*splat, output, *params.sequence_fps, make_convert_provenance(params.include_provenance, input));

            if (!prepare_conversion_motion(*splat, params))
                return false;

            ConvertProgressBar bar;
            const auto result = saveSplat(
                *splat, output, params.format, params.sog_iterations,
                params.rad_export_mode, params.spz_version,
                make_convert_provenance(params.include_provenance, input), ssogOptions(params),
                [&bar](const float progress, const std::string& stage) {
                    return bar.report(progress, stage);
                },
                params.output_fps);

            if (!result) {
                bar.abort();
                LOG_ERROR("Save failed: {}", result.error().format());
                std::println(stderr, "  Error: {}", result.error().message);
                return false;
            }

            bar.complete();
            std::println("  Done");
            return true;
        }

        bool mesh2splatFile(
            const std::filesystem::path& input,
            const std::vector<OutputTarget>& outputs,
            const param::Mesh2SplatParameters& params) {

            std::println("Converting mesh: {}", path_to_utf8(input));

            const auto loader = lfs::io::Loader::create();
            auto load_result = loader->load(input);
            if (!load_result) {
                LOG_ERROR("Mesh load failed: {}", load_result.error().format());
                std::println(stderr, "  Error: {}", load_result.error().message);
                return false;
            }

            auto* mesh_ptr = std::get_if<std::shared_ptr<MeshData>>(&load_result->data);
            if (!mesh_ptr || !*mesh_ptr) {
                LOG_ERROR("Not a mesh file: {}", path_to_utf8(input));
                std::println(stderr, "  Error: not a mesh file");
                return false;
            }

            const auto& mesh = **mesh_ptr;
            std::println("  Loaded {} vertices, {} faces", mesh.vertex_count(), mesh.face_count());

            auto splat = lfs::rendering::mesh_to_splat(
                mesh,
                params.options,
                [](const float progress, const std::string& stage) {
                    std::println("  {:3.0f}% {}", std::clamp(progress, 0.0f, 1.0f) * 100.0f, stage);
                    return true;
                });
            if (!splat) {
                LOG_ERROR("Mesh2Splat conversion failed: {}", splat.error());
                std::println(stderr, "  Error: {}", splat.error());
                return false;
            }

            std::println("  Generated {} gaussians", (*splat)->size());

            bool ok = true;
            for (const auto& output : outputs) {
                std::println("  Saving: {}", path_to_utf8(output.path));
                const auto result = saveSplat(**splat, output.path, output.format, params.sog_iterations,
                                              param::RadExportMode::Stream, params.spz_version,
                                              make_convert_provenance(params.include_provenance), ssogOptions(params));
                if (!result) {
                    LOG_ERROR("Save failed: {}", result.error().format());
                    std::println(stderr, "  Error: {}", result.error().message);
                    ok = false;
                }
            }

            if (ok)
                std::println("  Done");
            return ok;
        }

    } // namespace

    int run_converter(const param::ConvertParameters& params) {
        if (params.motion_tolerance &&
            (params.sequence_fps ||
             (params.format != param::OutputFormat::ASOG && params.format != param::OutputFormat::TRIGSBIN &&
              params.format != param::OutputFormat::PLY) ||
             !std::isfinite(*params.motion_tolerance) || *params.motion_tolerance <= 0)) {
            std::println(stderr, "Error: --motion-tolerance requires ASOG, TRiGS or single PLY output and a positive finite error in scene units");
            return 1;
        }
        if (params.opacity_tolerance &&
            (params.sequence_fps || params.format != param::OutputFormat::PLY ||
             !(*params.opacity_tolerance >= 0 && *params.opacity_tolerance <= 1))) {
            std::println(stderr, "Error: --opacity-tolerance requires single PLY output and an alpha error from 0 to 1");
            return 1;
        }
        if (params.sequence_fps) {
            if (!params.valid_sequence_output() ||
                (!isPlyExtension(params.input_path) && !isLichtExtension(params.input_path) &&
                 !core::has_extension(params.input_path, ".trigsbin") && !core::has_extension(params.input_path, ".asog")) ||
                !core::native_fs::is_regular_file(params.input_path) || core::native_fs::exists(params.output_path)) {
                std::println(stderr, "Error: sampling requires a temporal PLY, .licht, .trigsbin or .asog file, 1-240 FPS and a new output directory");
                return 1;
            }
            try {
                return convertFile(params.input_path, params.output_path, params, false) ? 0 : 1;
            } catch (const std::exception& error) {
                LOG_ERROR("Temporal sequence sampling failed: {}", error.what());
                std::println(stderr, "Error sampling temporal sequence: {}", error.what());
                return 1;
            }
        }
        const auto files = getInputFiles(params.input_path, CONVERT_EXTENSIONS);
        if (files.empty()) {
            LOG_ERROR("No convertible files in: {}", path_to_utf8(params.input_path));
            std::println(stderr, "Error: No .ply, .sog, .ssog, .spz, .usd, .usda, .usdc, .usdz, .resume, .rad, or .licht files found");
            return 1;
        }

        std::println("Found {} file(s) to convert", files.size());

        int succeeded = 0, skipped = 0, failed = 0;
        bool overwrite_all = false;

        for (const auto& input : files) {
            auto output_template = params.output_path;
            if (params.format == param::OutputFormat::SSOG && files.size() > 1 && !output_template.empty()) {
                output_template = generate_ssog_batch_output_path(output_template, input);
            }
            const auto output = generate_converter_output_path(input, output_template, params.format, "_converted");

            const bool replace_existing = lfs::core::native_fs::exists(output);
            if (replace_existing && !overwrite_all && !params.overwrite) {
                const auto choice = ask_overwrite(output, std::cin, std::cout);
                if (choice == OverwriteChoice::NO) {
                    std::println("  Skipped");
                    ++skipped;
                    continue;
                }
                if (choice == OverwriteChoice::ALL) {
                    overwrite_all = true;
                }
            }

            if (convertFile(input, output, params, replace_existing)) {
                ++succeeded;
            } else {
                ++failed;
            }
        }

        std::println("\nDone: {} succeeded, {} skipped, {} failed", succeeded, skipped, failed);
        return failed > 0 ? 1 : 0;
    }

    int run_mesh2splat(const param::Mesh2SplatParameters& params) {
        const auto files = getInputFiles(params.input_path, MESH_EXTENSIONS);
        if (files.empty()) {
            LOG_ERROR("No mesh files in: {}", path_to_utf8(params.input_path));
            std::println(stderr, "Error: No .obj, .fbx, .gltf, .glb, .stl, .dae, .3ds, .mesh, or mesh .ply files found");
            return 1;
        }

        std::println("Found {} mesh file(s) to convert", files.size());

        int succeeded = 0, skipped = 0, failed = 0;
        bool overwrite_all = false;

        for (const auto& input : files) {
            const auto outputs = generateMesh2SplatOutputs(input, params);

            bool skip = false;
            for (const auto& output : outputs) {
                if (lfs::core::native_fs::exists(output.path) && !overwrite_all && !params.overwrite) {
                    const auto choice = ask_overwrite(output.path, std::cin, std::cout);
                    if (choice == OverwriteChoice::NO) {
                        skip = true;
                        break;
                    }
                    if (choice == OverwriteChoice::ALL) {
                        overwrite_all = true;
                    }
                }
            }
            if (skip) {
                std::println("  Skipped");
                ++skipped;
                continue;
            }

            if (mesh2splatFile(input, outputs, params)) {
                ++succeeded;
            } else {
                ++failed;
            }
        }

        std::println("\nDone: {} succeeded, {} skipped, {} failed", succeeded, skipped, failed);
        return failed > 0 ? 1 : 0;
    }

    int run_voxelizer(const core::args::VoxelizeMode& options) {
        HeadlessRunCoordinator run;
        try {
            options.settings.validate();
            const auto binary = std::filesystem::path(options.output_path).replace_extension(".bin");
            std::filesystem::path existing;
            for (const auto& target : {options.output_path, binary}) {
                std::error_code ec;
                if (target == options.input_path || core::native_fs::equivalent(target, options.input_path, ec))
                    throw std::invalid_argument("Voxel output must not replace the input splat file");
                if (core::native_fs::exists(target)) {
                    if (!core::native_fs::is_regular_file(target))
                        throw std::invalid_argument("Not a regular output file: " + core::path_to_utf8(target));
                    existing = target;
                }
            }
            if (!options.overwrite && !existing.empty()) {
                std::println("Both {} and {} will be replaced.", core::path_to_utf8(options.output_path),
                             core::path_to_utf8(binary));
                if (ask_overwrite(existing, std::cin, std::cout) == OverwriteChoice::NO)
                    return 0;
            }
            TerminalProgressBar bar("Voxelize");
            const auto stop = run.stop_token();
            const auto progress = std::bind_front(&TerminalProgressBar::report, &bar);
            auto source = io::loadCollisionSource(options.input_path, stop, io::scale_export_progress(progress, 0, .2f));
            auto volume = core::generateCollision(source, options.settings, stop, io::scale_export_progress(progress, .2f, .8f), {}, io::checkCollisionExportMixedBlocks);
            source = {};
            io::exportCollision(volume, options.output_path, glm::mat4(1), stop, io::scale_export_progress(progress, .8f, 1));
            bar.complete();
            std::println("Saved {} occupied voxels, cell size {} scene units: {}", volume.occupied_count,
                         volume.settings.voxel_size, core::path_to_utf8(options.output_path));
            return 0;
        } catch (const std::exception& error) {
            LOG_ERROR("Voxelization failed: {}", error.what());
            std::println(stderr, "Voxelization failed: {}", error.what());
            return run.interrupted() ? run.interrupted_exit_code() : 1;
        }
    }
} // namespace lfs::app
