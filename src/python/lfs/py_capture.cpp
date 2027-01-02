/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "py_capture.hpp"

#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "io/capture_range.hpp"
#include "io/tersus_capture_io.hpp"
#include "io/video/log_luts.hpp"
#include "io/video/video_color.hpp"
#include "preprocessing/video_mask_extraction.hpp"
#include "py_error.hpp"
#include "py_tensor.hpp"
#include "py_video_color.hpp"
#include "slam/capture_clip_export.hpp"
#include "slam/capture_mask.hpp"
#include "slam/capture_ops.hpp"
#include "slam/capture_source.hpp"
#include "visualizer/app_store.hpp"

#include <core/nn/ops.hpp>

#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace lfs::python {
    namespace {
        nb::object jsonToPython(const nlohmann::json& j) {
            if (j.is_null())
                return nb::none();
            if (j.is_boolean())
                return nb::cast(j.get<bool>());
            if (j.is_number_integer())
                return nb::cast(j.get<int64_t>());
            if (j.is_number_unsigned())
                return nb::cast(j.get<uint64_t>());
            if (j.is_number_float())
                return nb::cast(j.get<double>());
            if (j.is_string())
                return nb::cast(j.get<std::string>());
            if (j.is_array()) {
                nb::list out;
                for (const auto& item : j)
                    out.append(jsonToPython(item));
                return out;
            }
            if (j.is_object()) {
                nb::dict out;
                for (const auto& [k, v] : j.items())
                    out[nb::str(k.c_str(), k.size())] = jsonToPython(v);
                return out;
            }
            return nb::none();
        }

        core::Tensor optTensor(const std::optional<PyTensor>& t) {
            return (t && t->tensor().is_valid()) ? t->tensor() : core::Tensor{};
        }

        preprocessing::VideoMaskDirection parseDirection(const std::string& value) {
            if (value == "both" || value == "BOTH")
                return preprocessing::VideoMaskDirection::Both;
            if (value == "forward" || value == "FORWARD")
                return preprocessing::VideoMaskDirection::Forward;
            if (value == "reverse" || value == "REVERSE")
                return preprocessing::VideoMaskDirection::Reverse;
            throw std::invalid_argument("Invalid mask tracking direction: " + value);
        }

        std::shared_ptr<slam::CaptureMaskRangeJob> launchMaskRange(
            const std::shared_ptr<slam::CaptureSource>& source,
            const io::CaptureRange& range,
            const size_t lens,
            const uint64_t seed_frame,
            const std::vector<std::array<float, 3>>& points,
            const std::optional<std::array<float, 4>>& box,
            const std::optional<PyTensor>& seed_mask,
            const std::optional<std::pair<uint64_t, uint64_t>>& frame_window,
            const std::string& weights,
            const int dilation,
            const bool apply_lens_circle,
            const std::optional<double> circle_radius_fraction,
            const std::string& direction,
            const bool keep_subject,
            const int preview_mask_size,
            const std::string& cache_dir,
            const std::optional<int> reviewed_border_offset,
            const std::optional<bool> convert_hdr_to_sdr,
            const std::string& color_transform, const ClipColorTransforms& clip_color_transforms) {
            if (!source)
                throw std::invalid_argument("mask_range: source must not be None");
            slam::CaptureMaskRangeRequest req;
            req.lens = lens;
            req.seed_source_frame = seed_frame;
            req.points = points;
            req.box = box;
            if (seed_mask)
                req.seed_mask = seed_mask->tensor();
            req.frame_window = frame_window;
            if (!weights.empty())
                req.weights = core::utf8_to_path(weights);
            req.dilation_radius = dilation;
            req.reviewed_border_offset = reviewed_border_offset;
            req.apply_lens_circle = apply_lens_circle;
            req.circle_radius_fraction = circle_radius_fraction;
            req.direction = parseDirection(direction);
            req.keep_subject = keep_subject;
            req.preview_mask_size = preview_mask_size;
            if (!cache_dir.empty())
                req.cache_dir = core::utf8_to_path(cache_dir);
            req.color = resolveOptionalPythonVideoColorOptions(convert_hdr_to_sdr, color_transform, clip_color_transforms);

            nb::gil_scoped_release release;
            return source->maskRange(range, std::move(req));
        }

        std::shared_ptr<slam::CaptureOperatorMaskJob> launchOperatorMask(
            const std::shared_ptr<slam::CaptureSource>& source,
            const io::CaptureRange& range,
            const double fps,
            const std::optional<bool> convert_hdr_to_sdr,
            const std::string& color_transform,
            const ClipColorTransforms& clip_color_transforms) {
            if (!source)
                throw std::invalid_argument("find_operator_masks: source must not be None");
            const auto color = resolveOptionalPythonVideoColorOptions(
                convert_hdr_to_sdr, color_transform, clip_color_transforms);
            nb::gil_scoped_release release;
            return source->findOperatorMasks(range, fps, color);
        }
    } // namespace

    namespace {
        struct ExtractionControl {
            std::atomic<bool> stop{false};
            std::atomic<float> progress{0};
            void update(size_t current, size_t total) {
                if (total)
                    progress.store(std::min(1.0f, static_cast<float>(current) / static_cast<float>(total)));
            }
        };

        nb::python_error partialExtractionError(const char* message, size_t written_frames) {
            auto error = nb::borrow<nb::object>(PyExc_RuntimeError)(message);
            error.attr("written_frames") = nb::int_(written_frames);
            PyErr_SetObject(PyExc_RuntimeError, error.ptr());
            return nb::python_error();
        }

        nb::object prepareClip(const nb::dict& settings,
                               const std::vector<std::tuple<double, double, double>>& segments,
                               const slam::CaptureMaskSpec* reviewed_masks,
                               std::vector<double> frame_times,
                               const size_t first_frame) {
            const auto str = [&](const char* key) { return nb::cast<std::string>(settings[key]); };
            const auto flag = [&](const char* key) { return nb::cast<bool>(settings[key]); };
            const auto number = [&](const char* key) { return nb::cast<int>(settings[key]); };
            io::VideoFrameExtractor::Params p;
            p.video_path = core::utf8_to_path(str("video"));
            p.mode = str("mode") == "fps" ? io::ExtractionMode::FPS : io::ExtractionMode::INTERVAL;
            p.fps = nb::cast<double>(settings["fps"]);
            p.frame_interval = number("interval");
            p.format = str("format") == "png" ? io::ImageFormat::PNG : io::ImageFormat::JPG;
            p.jpg_quality = number("quality");
            const auto pattern = io::resolveFramePattern(p.video_path, number("preset"), str("pattern"), p.filename_pattern);
            if (pattern != io::FramePatternError::None)
                throw nb::value_error(pattern == io::FramePatternError::Placeholder
                                          ? "video_extractor.naming_error_placeholder"
                                          : "video_extractor.naming_error_filename");
            p.first_source_frame_number = number("first");
            p.generate_metadata = flag("metadata");
            p.sharpness.enabled = flag("sharp");
            p.sharpness.threshold = nb::cast<double>(settings["threshold"]);
            p.sharpness.window_mode = str("strategy") == "window";
            p.sharpness.window_candidates_target = number("candidates");
            const auto algorithm = str("algorithm");
            p.sharpness.algorithm = algorithm == "combined" ? io::SharpnessAlgorithm::COMBINED : algorithm == "tenengrad" ? io::SharpnessAlgorithm::TENENGRAD
                                                                                                                          : io::SharpnessAlgorithm::LAPLACIAN;
            const auto size = str("size");
            p.resolution_mode = size == "original" ? io::ResolutionMode::Original : size == "custom" ? io::ResolutionMode::Custom
                                                                                                     : io::ResolutionMode::Scale;
            p.scale = static_cast<float>(number("scale")) / 100;
            p.custom_width = number("width");
            p.custom_height = number("height");
            p.rotation = number("rotation");
            p.convert_hdr_to_sdr = flag("tonemap");
            if (settings.contains("color_transform")) {
                const auto overrides = settings.contains("clip_color_transforms")
                                           ? nb::cast<ClipColorTransforms>(settings["clip_color_transforms"])
                                           : ClipColorTransforms{};
                p.color = resolvePythonVideoColorOptions(
                              std::nullopt, str("color_transform"), io::video::VideoColorMode::HdrToSdr, overrides)
                              .forPath(p.video_path);
            }
            for (const auto& [start, end, sample_time] : segments)
                p.segments.push_back({start, end, sample_time});

            preprocessing::VideoMaskExtractionOptions options;
            options.enabled = flag("mask");
            const bool sparse_masks = settings.contains("sparse_reviewed_masks") && flag("sparse_reviewed_masks");
            auto masks = reviewed_masks ? std::optional(*reviewed_masks) : std::nullopt;
            auto& mask = options.masking;
            if (options.enabled) {
                mask.weights = core::utf8_to_path(str("model"));
                mask.require_operator = flag("required");
                mask.dilation_radius = number("dilation");
                if (flag("circle")) {
                    options.circle = {0.5, 0.5, 0.5, 0.5};
                    mask.recenter_fisheye = flag("recenter");
                    mask.fisheye_fov_degrees = nb::cast<double>(settings["fov"]);
                    mask.view_fov_degrees = nb::cast<double>(settings["view"]);
                }
                if (flag("manual")) {
                    preprocessing::VideoMaskSeedPrompt seed;
                    seed.frame = number("seed");
                    seed.points.push_back({nb::cast<float>(settings["x"]), nb::cast<float>(settings["y"]), 1});
                    mask.prompt = std::move(seed);
                }
            }

            auto prepared = [&] {
                nb::gil_scoped_release release;
                return slam::prepareCaptureClipExport({
                    std::move(p),
                    std::move(options),
                    std::move(masks),
                    std::move(frame_times),
                    first_frame,
                    sparse_masks,
                });
            }();
            // NOLINTNEXTLINE(bugprone-exception-escape): nanobind translates exceptions to Python.
            return nb::cpp_function([prepared = std::move(prepared)](const std::string& destination, ExtractionControl& control) {
                const auto output = core::utf8_to_path(destination);
                auto result = [&] {
                    nb::gil_scoped_release release;
                    return slam::runCaptureClipExport(prepared, output, [&] { return control.stop.load(); }, [&](size_t current, size_t total) { control.update(current, total); });
                }();
                if (!result) {
                    raise_typed_python_error(result.error());
                    nb::python_error error;
                    for (const auto& frame : result.error().frames()) {
                        for (const auto& field : frame.fields.entries()) {
                            if (field.key == "written_frames")
                                if (const auto* count = std::get_if<std::uint64_t>(&field.value))
                                    error.value().attr("written_frames") = nb::int_(*count);
                        }
                    }
                    throw error;
                }
                const auto count = result->frames.size();
                if (prepared.masks)
                    return nb::make_tuple(count, result->warning, nb::none());
                auto review = nb::cpp_function([frames = std::move(result->frames), video = prepared.params.video_path,
                                                output, weights = prepared.masking.masking.weights, run = core::generate_uuid_v4()] {
                    std::vector<std::filesystem::path> paths;
                    for (const auto& frame : frames)
                        paths.push_back(frame.path);
                    if (!paths.empty())
                        core::events::cmd::OpenImagePreview{.paths = std::move(paths), .weights = weights, .frames = frames, .video = video, .output = output, .run = run}.emit();
                });
                return nb::make_tuple(count, result->warning, review);
            });
        }
    } // namespace

    void register_capture(nb::module_& m) {
        nb::class_<ExtractionControl>(m, "FrameExtractionControl", "Progress and cancellation for a frame export. Use a fresh control for each run.")
            .def(nb::init<>())
            .def("reset_progress", [](ExtractionControl& c) { c.progress.store(0); })
            .def("cancel", [](ExtractionControl& c) { c.stop.store(true); })
            .def_prop_ro("cancelled", [](const ExtractionControl& c) { return c.stop.load(); })
            .def_prop_ro("progress", [](const ExtractionControl& c) { return c.progress.load(); });
        m.def("_extraction_progress", [](const float value) {
            vis::AppStore::TaskProgressState state;
            state.active = value >= 0.0f;
            state.progress = std::max(0.0f, value);
            vis::app_store().frame_extraction_progress.set(state);
        });
        m.def("_prepare_clip", &prepareClip, nb::arg("settings"), nb::arg("segments"),
              nb::arg("reviewed_masks") = nb::none(), nb::arg("frame_times") = std::vector<double>{},
              nb::arg("first_frame") = size_t(0));
        m.def("_fps_sample_count", &io::calculateFpsSampleCount);
        nb::class_<std::stop_source>(m, "OpenCancellation", "Cancellation handle for opening or updating a capture source.")
            .def(nb::init<>())
            .def("cancel", &std::stop_source::request_stop);
        nb::class_<io::CaptureSpan>(m, "CaptureSpan", "Time interval in canonical capture seconds.")
            .def(nb::init<>())
            .def(nb::init<double, double>(), nb::arg("start") = 0.0, nb::arg("end") = -1.0)
            .def_rw("start", &io::CaptureSpan::start)
            .def_rw("end", &io::CaptureSpan::end)
            .def("__repr__", [](const io::CaptureSpan& s) {
                return "CaptureSpan(" + std::to_string(s.start) + ", " + std::to_string(s.end) + ")";
            });

        nb::enum_<io::CaptureDensityMode>(m, "CaptureDensityMode")
            .value("ALL", io::CaptureDensityMode::All)
            .value("EVERY_NTH", io::CaptureDensityMode::EveryNth)
            .value("BY_DISTANCE", io::CaptureDensityMode::ByDistance)
            .value("FPS", io::CaptureDensityMode::Fps)
            .value("SHARPEST_IN_WINDOW", io::CaptureDensityMode::SharpestInWindow);

        nb::class_<io::CaptureRange>(
            m, "CaptureRange",
            "Canonical time range, exclusions, and density rule shared by extraction, masking, and SLAM.")
            .def(nb::init<>())
            .def_rw("in_time", &io::CaptureRange::in_time)
            .def_rw("out_time", &io::CaptureRange::out_time)
            .def_rw("excluded_spans", &io::CaptureRange::excluded_spans)
            .def_rw("density", &io::CaptureRange::density)
            .def_rw("clip_density", &io::CaptureRange::clip_density)
            .def_rw("clip_density_param", &io::CaptureRange::clip_density_param)
            .def_rw("every_n", &io::CaptureRange::every_n)
            .def_rw("min_distance_m", &io::CaptureRange::min_distance_m)
            .def_rw("min_angle_deg", &io::CaptureRange::min_angle_deg)
            .def_rw("target_fps", &io::CaptureRange::target_fps)
            .def("normalize", &io::CaptureRange::normalize, nb::arg("duration") = -1.0)
            .def("set_in", &io::CaptureRange::setIn, nb::arg("time_s"), nb::arg("duration") = -1.0)
            .def("set_out", &io::CaptureRange::setOut, nb::arg("time_s"), nb::arg("duration") = -1.0)
            .def("reset", &io::CaptureRange::reset, nb::arg("duration") = -1.0)
            .def("exclude_span", &io::CaptureRange::excludeSpan,
                 nb::arg("start_s"), nb::arg("end_s"), nb::arg("duration") = -1.0)
            .def("restore_span", &io::CaptureRange::restoreSpan, nb::arg("start_s"), nb::arg("end_s"))
            .def("remove_excluded_span", &io::CaptureRange::removeExcludedSpan, nb::arg("index"))
            .def("split_or_join_at", &io::CaptureRange::splitOrJoinAt,
                 nb::arg("time_s"), nb::arg("duration"), nb::arg("cut_half_width_s") = 0.25)
            .def("kept_segments", &io::CaptureRange::keptSegments, nb::arg("duration") = -1.0)
            .def("is_time_kept", &io::CaptureRange::isTimeKept, nb::arg("time_s"), nb::arg("tolerance_s") = 1e-6)
            .def("is_time_excluded", &io::CaptureRange::isTimeExcluded,
                 nb::arg("time_s"), nb::arg("tolerance_s") = 1e-6)
            .def("is_default", &io::CaptureRange::isDefault, nb::arg("duration") = -1.0)
            .def(
                "select_frame_indices",
                [](const io::CaptureRange& r,
                   const std::vector<double>& frame_times,
                   const std::vector<std::array<double, 3>>& positions,
                   const std::vector<double>& yaws_rad,
                   const std::vector<double>& sharpness) {
                    return r.selectFrameIndices(frame_times, positions, yaws_rad, sharpness);
                },
                nb::arg("frame_times"),
                nb::arg("positions") = std::vector<std::array<double, 3>>{},
                nb::arg("yaws_rad") = std::vector<double>{},
                nb::arg("sharpness") = std::vector<double>{});

        nb::class_<slam::CaptureMaskSpec>(
            m, "CaptureMaskSpec",
            "Unified per-lens and per-frame valid-pixel mask stack (255=valid, 0=masked) fed into SLAM & export.")
            .def(nb::init<>())
            .def_rw("enable_lens_circle", &slam::CaptureMaskSpec::enable_lens_circle)
            .def_rw("lens_circle_radius_fraction", &slam::CaptureMaskSpec::lens_circle_radius_fraction)
            .def(
                "set_lens_circle_radius_fraction",
                [](slam::CaptureMaskSpec& spec, const size_t lens, const double fraction) {
                    if (lens >= slam::CaptureMaskSpec::kMaxMaskLenses)
                        throw std::out_of_range("lens index exceeds maximum supported lenses (32)");
                    spec.setLensCircleRadiusFraction(lens, fraction);
                },
                nb::arg("lens"), nb::arg("fraction"),
                "Set an explicit per-lens valid circle radius fraction relative to min(width, height).")
            .def(
                "effective_circle_radius_fraction",
                [](const slam::CaptureMaskSpec& spec, const size_t lens, const double default_fraction) {
                    return spec.effectiveCircleRadiusFraction(lens, default_fraction);
                },
                nb::arg("lens"), nb::arg("default_fraction") = 0.0,
                "Resolve the effective valid circle radius fraction for a lens.")
            .def_rw("enable_rim_occluder", &slam::CaptureMaskSpec::enable_rim_occluder)
            .def(
                "set_static_lens_mask",
                [](slam::CaptureMaskSpec& spec, const size_t lens, const PyTensor& mask) {
                    if (lens >= slam::CaptureMaskSpec::kMaxMaskLenses)
                        throw std::out_of_range("lens index exceeds maximum supported lenses (32)");
                    spec.ensureLensCount(lens + 1);
                    spec.static_lens_valid_mask[lens] = slam::normalizeBinaryMaskU8(mask.tensor());
                },
                nb::arg("lens"), nb::arg("mask"),
                "Set static per-lens valid-pixel mask (uint8 2D tensor, nonzero=valid, 0=masked).")
            .def(
                "set_static_lens_unmask",
                [](slam::CaptureMaskSpec& spec, const size_t lens, const PyTensor& mask) {
                    if (lens >= slam::CaptureMaskSpec::kMaxMaskLenses)
                        throw std::out_of_range("lens index exceeds maximum supported lenses (32)");
                    spec.ensureLensCount(lens + 1);
                    spec.static_lens_unmask_mask[lens] = slam::normalizeBinaryMaskU8(mask.tensor());
                },
                nb::arg("lens"), nb::arg("mask"),
                "Set static per-lens erase/unmask mask (uint8 2D tensor, nonzero=erased across all frames).")
            .def(
                "set_static_lens_mask_file",
                [](slam::CaptureMaskSpec& spec, const size_t lens, const std::string& path) {
                    if (lens >= slam::CaptureMaskSpec::kMaxMaskLenses)
                        throw std::out_of_range("lens index exceeds maximum supported lenses (32)");
                    return spec.setStaticLensMaskFromFile(lens, core::utf8_to_path(path));
                },
                nb::arg("lens"), nb::arg("path"),
                "Load a static per-lens valid-pixel mask image from disk.")
            .def(
                "add_static_lens_mask_file",
                [](slam::CaptureMaskSpec& spec, const size_t lens, const std::string& path) {
                    if (lens >= slam::CaptureMaskSpec::kMaxMaskLenses)
                        throw std::out_of_range("lens index exceeds maximum supported lenses (32)");
                    return spec.addStaticLensMaskFromFile(lens, core::utf8_to_path(path));
                },
                nb::arg("lens"), nb::arg("path"),
                "Combine another static per-lens valid-pixel mask image additively from disk.")
            .def(
                "load_mask_directory",
                [](slam::CaptureMaskSpec& spec, const size_t lens, const std::string& dir_path) {
                    if (lens >= slam::CaptureMaskSpec::kMaxMaskLenses)
                        throw std::out_of_range("lens index exceeds maximum supported lenses (32)");
                    return spec.loadFrameMasksFromDirectory(lens, core::utf8_to_path(dir_path));
                },
                nb::arg("lens"), nb::arg("dir_path"),
                "Attach naturally ordered per-frame mask images from a directory for the given lens.")
            .def(
                "clear_static_lens_mask",
                [](slam::CaptureMaskSpec& spec, const size_t lens) {
                    if (lens >= slam::CaptureMaskSpec::kMaxMaskLenses)
                        throw std::out_of_range("lens index exceeds maximum supported lenses (32)");
                    if (lens < spec.static_lens_valid_mask.size())
                        spec.static_lens_valid_mask[lens] = {};
                    if (lens < spec.static_lens_unmask_mask.size())
                        spec.static_lens_unmask_mask[lens] = {};
                    if (lens < spec.external_static_lens_valid_mask.size())
                        spec.external_static_lens_valid_mask[lens] = {};
                    if (lens < spec.extra_external_static_lens_masks.size())
                        spec.extra_external_static_lens_masks[lens].clear();
                },
                nb::arg("lens"))
            .def(
                "set_clip_mask",
                [](slam::CaptureMaskSpec& spec, const size_t lens, const uint64_t first, const uint64_t stop,
                   const PyTensor& mask) {
                    if (lens >= slam::CaptureMaskSpec::kMaxMaskLenses || first >= stop)
                        throw std::invalid_argument("Invalid Capture clip mask range");
                    auto valid = slam::normalizeBinaryMaskU8(mask.tensor());
                    if (!valid.is_valid())
                        throw std::invalid_argument("Capture clip mask must be a uint8 image");
                    for (auto& clip : spec.clip_masks) {
                        if (clip.lens != lens || clip.stop <= first || stop <= clip.first)
                            continue;
                        if (clip.first != first || clip.stop != stop)
                            throw std::invalid_argument("Overlapping Capture clip mask ranges");
                        clip.valid = std::move(valid);
                        return;
                    }
                    spec.ensureLensCount(lens + 1);
                    spec.clip_masks.push_back({lens, first, stop, std::move(valid)});
                },
                nb::arg("lens"), nb::arg("first"), nb::arg("stop"), nb::arg("mask"))
            .def(
                "set_clip_unmask",
                [](slam::CaptureMaskSpec& spec, const size_t lens, const uint64_t first, const uint64_t stop,
                   const PyTensor& mask) {
                    if (lens >= slam::CaptureMaskSpec::kMaxMaskLenses || first >= stop)
                        throw std::invalid_argument("Invalid Capture clip unmask range");
                    auto unmask = slam::normalizeBinaryMaskU8(mask.tensor());
                    if (!unmask.is_valid())
                        throw std::invalid_argument("Capture clip unmask must be a uint8 image");
                    for (auto& clip : spec.clip_unmask_masks) {
                        if (clip.lens != lens || clip.stop <= first || stop <= clip.first)
                            continue;
                        if (clip.first != first || clip.stop != stop)
                            throw std::invalid_argument("Overlapping Capture clip unmask ranges");
                        clip.valid = std::move(unmask);
                        return;
                    }
                    spec.ensureLensCount(lens + 1);
                    spec.clip_unmask_masks.push_back({lens, first, stop, std::move(unmask)});
                },
                nb::arg("lens"), nb::arg("first"), nb::arg("stop"), nb::arg("mask"))
            .def(
                "set_frame_mask",
                [](slam::CaptureMaskSpec& spec, const size_t lens, const uint64_t frame_index, const PyTensor& mask,
                   const bool replaces_static, const std::optional<PyTensor>& unmask) {
                    if (lens >= slam::CaptureMaskSpec::kMaxMaskLenses)
                        throw std::out_of_range("lens index exceeds maximum supported lenses (32)");
                    spec.ensureLensCount(lens + 1);
                    auto norm = slam::normalizeBinaryMaskU8(mask.tensor());
                    auto norm_unmask = unmask ? slam::normalizeBinaryMaskU8(unmask->tensor()) : core::Tensor{};
                    if (norm.is_valid())
                        spec.frame_valid_masks[lens][frame_index] = {
                            std::move(norm), replaces_static, replaces_static, true, std::move(norm_unmask)};
                    else
                        spec.frame_valid_masks[lens].erase(frame_index);
                },
                nb::arg("lens"), nb::arg("frame_index"), nb::arg("mask"), nb::arg("replaces_static") = false,
                nb::arg("unmask") = nb::none(),
                "Set per-frame valid-pixel mask (uint8 2D tensor, nonzero=valid, 0=masked).")
            .def(
                "set_frame_mask_path",
                [](slam::CaptureMaskSpec& spec, const size_t lens, const uint64_t frame_index,
                   const std::string& path) {
                    if (lens >= slam::CaptureMaskSpec::kMaxMaskLenses)
                        throw std::out_of_range("lens index exceeds maximum supported lenses (32)");
                    spec.ensureLensCount(lens + 1);
                    if (path.empty())
                        spec.frame_mask_paths[lens].erase(frame_index);
                    else
                        spec.frame_mask_paths[lens][frame_index] = core::utf8_to_path(path);
                },
                nb::arg("lens"), nb::arg("frame_index"), nb::arg("path"))
            .def(
                "clear_frame_masks",
                [](slam::CaptureMaskSpec& spec, const size_t lens) {
                    if (lens >= slam::CaptureMaskSpec::kMaxMaskLenses)
                        throw std::out_of_range("lens index exceeds maximum supported lenses (32)");
                    if (lens < spec.frame_valid_masks.size())
                        spec.frame_valid_masks[lens].clear();
                    if (lens < spec.frame_mask_paths.size())
                        spec.frame_mask_paths[lens].clear();
                },
                nb::arg("lens"))
            .def(
                "merge_job",
                [](slam::CaptureMaskSpec& spec, const std::shared_ptr<slam::CaptureMaskRangeJob>& job) {
                    if (job)
                        job->populateMaskSpec(spec);
                },
                nb::arg("job"),
                "Copy all tracked per-frame preview masks and native mask paths from a CaptureMaskRangeJob.")
            .def(
                "merge_operator_job",
                [](slam::CaptureMaskSpec& spec, const std::shared_ptr<slam::CaptureOperatorMaskJob>& job) {
                    if (job)
                        job->populateMaskSpec(spec);
                },
                nb::arg("job"),
                "Copy automatic operator masks from a completed CaptureOperatorMaskJob.")
            .def_prop_ro("has_automatic_masks", &slam::CaptureMaskSpec::hasAutomaticMasks)
            .def_rw("automatic_masks_partial", &slam::CaptureMaskSpec::automatic_masks_partial)
            .def_prop_ro("has_external_masks", &slam::CaptureMaskSpec::hasExternalMasks)
            .def(
                "frame_mask_count",
                [](const slam::CaptureMaskSpec& spec, const size_t lens) -> size_t {
                    const size_t n1 = lens < spec.frame_valid_masks.size() ? spec.frame_valid_masks[lens].size() : 0;
                    const size_t n2 = lens < spec.frame_mask_paths.size() ? spec.frame_mask_paths[lens].size() : 0;
                    return std::max(n1, n2);
                },
                nb::arg("lens") = size_t(0))
            .def(
                "is_pixel_valid",
                [](const slam::CaptureMaskSpec& spec, const size_t lens, const uint64_t frame_index,
                   const double u_norm, const double v_norm, const int clearance_px) {
                    return spec.isPixelValid(lens, frame_index, u_norm, v_norm, nullptr, 0, 0, clearance_px);
                },
                nb::arg("lens"), nb::arg("frame_index"), nb::arg("u_norm"), nb::arg("v_norm"),
                nb::arg("clearance_px") = 0);

        nb::class_<slam::CaptureMaskRangeJob>(
            m, "CaptureMaskRangeJob",
            "Async SAM 2 video-sequence masking job operating on a CaptureSource + CaptureRange.")
            .def("cancel", &slam::CaptureMaskRangeJob::cancel)
            .def("wait", &slam::CaptureMaskRangeJob::wait, nb::call_guard<nb::gil_scoped_release>())
            .def_prop_ro("lens", &slam::CaptureMaskRangeJob::lens)
            .def("status", [](const slam::CaptureMaskRangeJob& job) {
                const auto st = job.status();
                nb::dict d;
                d["running"] = st.running;
                d["done"] = st.done;
                d["cancelled"] = st.cancelled;
                d["stage"] = st.stage;
                d["completed"] = st.completed;
                d["total"] = st.total;
                d["progress"] = st.progress;
                d["wall_seconds"] = st.wall_seconds;
                d["warning"] = st.warning;
                d["error"] = st.error;
                return d;
            })
            .def("coverage", [](const slam::CaptureMaskRangeJob& job) {
                nb::list out;
                for (const auto& c : job.coverage()) {
                    nb::dict d;
                    d["frame"] = c.source_frame;
                    d["time_s"] = c.time_s;
                    d["found"] = c.found;
                    d["score"] = c.score;
                    d["masked_fraction"] = c.masked_fraction;
                    out.append(d);
                }
                return out;
            })
            .def("preview_mask", [](const slam::CaptureMaskRangeJob& job, const uint64_t source_frame) -> nb::object {
                    auto t = job.previewMask(source_frame);
                    return t.is_valid() ? nb::cast(PyTensor(std::move(t))) : nb::none(); }, nb::arg("source_frame"))
            .def("mask_paths", [](const slam::CaptureMaskRangeJob& job) {
                nb::dict out;
                for (const auto& [src_idx, p] : job.allMaskPaths())
                    out[nb::cast(src_idx)] = core::path_to_utf8(p);
                return out; })
            .def("mask_count", [](const slam::CaptureMaskRangeJob& job) { return job.allMaskPaths().size(); })
            .def("populate_mask_spec", &slam::CaptureMaskRangeJob::populateMaskSpec, nb::arg("spec"));

        nb::class_<slam::CaptureOperatorMaskJob>(
            m, "CaptureOperatorMaskJob",
            "Async automatic camera-operator detection and tracking job for dual-fisheye video CaptureSources.")
            .def("cancel", &slam::CaptureOperatorMaskJob::cancel)
            .def("wait", &slam::CaptureOperatorMaskJob::wait, nb::call_guard<nb::gil_scoped_release>())
            .def("status", [](const slam::CaptureOperatorMaskJob& job) {
                const auto st = job.status();
                nb::dict d;
                d["running"] = st.running;
                d["done"] = st.done;
                d["cancelled"] = st.cancelled;
                d["phase"] = st.phase;
                d["completed"] = st.completed;
                d["total"] = st.total;
                d["clip_index"] = st.clip_index;
                d["clip_count"] = st.clip_count;
                d["lens"] = st.lens;
                d["source_frame"] = st.source_frame;
                d["progress"] = st.progress;
                d["wall_seconds"] = st.wall_seconds;
                d["operator_status"] = std::string(slam::operatorMaskStatusName(st.operator_status));
                d["error"] = st.error;
                return d;
            })
            .def("live_preview", [](const slam::CaptureOperatorMaskJob& job) {
                auto p = job.livePreview();
                nb::object left = p.left.is_valid() ? nb::cast(PyTensor(std::move(p.left))) : nb::none();
                nb::object right = p.right.is_valid() ? nb::cast(PyTensor(std::move(p.right))) : nb::none();
                nb::object mleft = p.mask_left.is_valid() ? nb::cast(PyTensor(std::move(p.mask_left))) : nb::none();
                nb::object mright = p.mask_right.is_valid() ? nb::cast(PyTensor(std::move(p.mask_right))) : nb::none();
                return nb::make_tuple(left, right, mleft, mright, p.revision);
            })
            .def("preview_mask", [](const slam::CaptureOperatorMaskJob& job, const size_t lens, const uint64_t source_frame, const int width, const int height) -> nb::object {
                    auto t = job.previewMask(lens, source_frame, width, height);
                    return t.is_valid() ? nb::cast(PyTensor(std::move(t))) : nb::none(); }, nb::arg("lens"), nb::arg("source_frame"), nb::arg("width") = 364, nb::arg("height") = 364)
            .def("masked_fraction", &slam::CaptureOperatorMaskJob::maskedFraction, nb::arg("lens"))
            .def("frame_count", &slam::CaptureOperatorMaskJob::frameCount, nb::arg("lens"))
            .def("masked_pair_count", &slam::CaptureOperatorMaskJob::maskedPairCount)
            .def("masked_frame_indices", &slam::CaptureOperatorMaskJob::maskedFrameIndices, nb::arg("lens"))
            .def("coverage", &slam::CaptureOperatorMaskJob::coverage, nb::arg("lens"))
            .def("populate_mask_spec", &slam::CaptureOperatorMaskJob::populateMaskSpec, nb::arg("spec"));

        nb::class_<slam::CaptureSource>(
            m, "CaptureSource",
            "Unified random-access capture source over MCAP, video, dual-fisheye recordings, and image folders.")
            .def_prop_ro("kind", [](const slam::CaptureSource& s) {
                return std::string(slam::captureSourceKindName(s.kind()));
            })
            .def_prop_ro("path", [](const slam::CaptureSource& s) { return core::path_to_utf8(s.path()); })
            .def_prop_ro("duration", &slam::CaptureSource::duration)
            .def_prop_ro("lens_count", &slam::CaptureSource::lensCount)
            .def_prop_ro("clip_count", &slam::CaptureSource::clipCount)
            .def("without_video", [](const slam::CaptureSource& s, size_t index, const std::stop_source* cancellation) {
                    nb::gil_scoped_release release;
                    return s.withoutVideo(index, cancellation ? cancellation->get_token() : std::stop_token{}); }, nb::arg("index"), nb::arg("cancellation").none() = nb::none(), "Rebuild a video source without the selected clip, reusing unchanged clip metadata.")
            .def("with_videos", [](const slam::CaptureSource& s, const std::vector<std::string>& paths, const std::stop_source* cancellation) {
                    std::vector<std::filesystem::path> fs_paths;
                    fs_paths.reserve(paths.size());
                    for (const auto& p : paths)
                        fs_paths.push_back(core::utf8_to_path(p));
                    nb::gil_scoped_release release;
                    return s.withVideos(fs_paths, cancellation ? cancellation->get_token() : std::stop_token{}); }, nb::arg("paths"), nb::arg("cancellation").none() = nb::none(), "Rebuild a video source with the given clip paths, reusing cached probes for unchanged clips.")
            .def_prop_ro("video_paths", [](const slam::CaptureSource& s) {
                std::vector<std::string> out;
                const auto paths = s.videoPaths();
                out.reserve(paths.size());
                for (const auto& p : paths)
                    out.push_back(core::path_to_utf8(p));
                return out; })
            .def("clips", [](const slam::CaptureSource& s) {
                nb::list out;
                for (const auto& c : s.clips()) {
                    nb::dict d;
                    d["path"] = core::path_to_utf8(c.path);
                    d["display_name"] = c.display_name;
                    d["start_time"] = c.start_time;
                    d["duration"] = c.duration;
                    d["start_frame"] = c.start_frame;
                    d["exact_video_times"] = c.exact_video_times;
                    d["frame_times_unavailable"] = c.frame_times_unavailable;
                    d["frame_count"] = c.frame_count;
                    d["width"] = c.width;
                    d["height"] = c.height;
                    d["fps"] = c.fps;
                    d["size_bytes"] = c.size_bytes;
                    d["color"] = c.preview.color;
                    d["hdr_type"] = c.preview.hdr_type;
                    d["hdr_to_sdr_supported"] = c.preview.hdr_to_sdr_supported;
                    d["assumed_sdr"] = c.preview.assumed_sdr;
                    d["log_profile"] = c.preview.log_profile;
                    d["projection"] = c.preview.projection;
                    d["projection_calibrated"] = bool(c.preview.calibration);
                    d["creation_epoch_s"] = c.creation_epoch_s;
                    d["take_group_index"] = c.take_group_index;
                    d["take_start_label"] = c.take_start_label;
                    d["eis_status"] = c.eis_status;
                    d["has_attitude"] = c.has_attitude;
                    d["has_gps"] = c.has_gps;
                    d["tracking_calibration_kind"] = c.tracking_calibration_kind;
                    out.append(d);
                }
                return out; })
            .def("clip_index_for_frame", &slam::CaptureSource::clipIndexForFrame, nb::arg("frame_index"))
            .def("clip_index_for_time", &slam::CaptureSource::clipIndexForTime, nb::arg("time_s"))
            .def_prop_ro("start_time_ns", &slam::CaptureSource::startTimeNs)
            .def_prop_ro("has_preview_point_cloud", &slam::CaptureSource::hasPreviewPointCloud)
            .def_prop_ro("preview_point_cloud_path", [](const slam::CaptureSource& s) { return s.previewPointCloudPath().empty() ? std::string{} : core::path_to_utf8(s.previewPointCloudPath()); })
            .def("_validate_packed_calibration", [](const slam::CaptureSource& source, const std::string& path) { source.validatePackedCalibration(core::utf8_to_path(path)); }, nb::arg("path"))
            .def("metadata", [](const slam::CaptureSource& s) { return jsonToPython(nlohmann::json::parse(s.metadataJson())); })
            .def("lenses", [](const slam::CaptureSource& s) {
                nb::list out;
                for (const auto& l : s.lenses()) {
                    nb::dict d;
                    d["name"] = l.name;
                    d["width"] = l.width;
                    d["height"] = l.height;
                    d["fx"] = l.fx;
                    d["fy"] = l.fy;
                    d["cx"] = l.cx;
                    d["cy"] = l.cy;
                    d["k"] = l.k;
                    d["is_fisheye"] = l.is_fisheye;
                    d["circle_radius_fraction"] = l.circle_radius_fraction;
                    out.append(d);
                }
                return out; })
            .def("frame_count", &slam::CaptureSource::frameCount, nb::arg("lens") = size_t(0))
            .def("frame_time", &slam::CaptureSource::frameTime, nb::arg("lens"), nb::arg("frame_index"))
            .def("frame_times", &slam::CaptureSource::frameTimes, nb::arg("lens") = size_t(0))
            .def("nearest_frame", &slam::CaptureSource::nearestFrame, nb::arg("lens"), nb::arg("time_s"))
            .def("capture_time", &slam::CaptureSource::captureTime, nb::arg("raw_timestamp_ns"))
            .def("image_frame_path", [](const slam::CaptureSource& s, const size_t lens, const size_t frame_index) { return core::path_to_utf8(s.imageFramePath(lens, frame_index)); }, nb::arg("lens"), nb::arg("frame_index"), "Original path for an image-folder frame, or an empty string.")
            .def("read_encoded", [](const slam::CaptureSource& s, const size_t lens, const size_t frame_index) {
                    std::vector<uint8_t> data;
                    {
                        nb::gil_scoped_release release;
                        data = s.readEncoded(lens, frame_index);
                    }
                    return nb::bytes(reinterpret_cast<const char*>(data.data()), data.size()); }, nb::arg("lens"), nb::arg("frame_index"))
            .def("set_color_options", [](slam::CaptureSource& s, const std::optional<bool> convert_hdr_to_sdr, const std::string& color_transform, const ClipColorTransforms& clip_color_transforms) {
                    const auto options = resolvePythonVideoColorOptions(
                        convert_hdr_to_sdr, color_transform, io::video::VideoColorMode::HdrToSdr, clip_color_transforms);
                    nb::gil_scoped_release release;
                    s.setColorOptions(options); }, nb::kw_only(), nb::arg("convert_hdr_to_sdr") = nb::none(), nb::arg("color_transform") = "", nb::arg("clip_color_transforms") = ClipColorTransforms{}, "Set the input color conversion used by previews, exports and mask tracking: 'auto', 'original', "
                                                                                                                                                                                                                                                                                                                                                                "'hdr_to_sdr', 'builtin:<id>' (see log_profiles()) or the path of a 3D .cube LUT. "
                                                                                                                                                                                                                                                                                                                                                                "clip_color_transforms maps the paths of individual videos to their own conversion.")
            .def("color_options", [](const slam::CaptureSource& s) {
                const auto options = s.colorOptions();
                nb::dict d;
                d["mode"] = std::string(io::video::videoColorModeName(options.mode));
                d["color_transform"] = io::video::videoColorSpec(options);
                ClipColorTransforms clips;
                for (const auto& [path, color] : options.per_path_overrides)
                    clips.emplace(core::path_to_utf8(path), io::video::videoColorSpec(color));
                d["clip_color_transforms"] = clips;
                d["convert_hdr_to_sdr"] = options.mode == io::video::VideoColorMode::HdrToSdr ||
                                          options.mode == io::video::VideoColorMode::Auto;
                return d; })
            .def("read_preview", [](const slam::CaptureSource& s, const size_t lens, const size_t frame_index, const int max_dim, const std::optional<bool> convert_hdr_to_sdr, const std::string& color_transform, const ClipColorTransforms& clip_color_transforms) -> nb::object {
                    const auto color = resolveOptionalPythonVideoColorOptions(convert_hdr_to_sdr, color_transform, clip_color_transforms);
                    core::Tensor img;
                    {
                        nb::gil_scoped_release release;
                        img = s.readPreview(lens, frame_index, max_dim, color);
                    }
                    return img.is_valid() ? nb::cast(PyTensor(std::move(img))) : nb::none(); }, nb::arg("lens"), nb::arg("frame_index"), nb::arg("max_dim") = 364, nb::kw_only(), nb::arg("convert_hdr_to_sdr") = nb::none(), nb::arg("color_transform") = "", nb::arg("clip_color_transforms") = ClipColorTransforms{})
            .def("odometry", [](const slam::CaptureSource& s) -> nb::object {
                const auto& od = s.odometry();
                if (!od)
                    return nb::none();
                nb::dict d;
                d["times_s"] = od->times_s;
                d["positions_world"] = od->positions_world;
                d["positions_dataset"] = od->positions_dataset;
                d["yaws_rad"] = od->yaws_rad;
                d["speeds_mps"] = od->speeds_mps;
                d["path_length_m"] = od->path_length_m;
                d["at_rest_spans"] = od->at_rest_spans;
                return d; })
            .def("load_preview_point_cloud", [](const slam::CaptureSource& s, const int keep_every) -> nb::object {
                    std::pair<core::Tensor, core::Tensor> res;
                    {
                        nb::gil_scoped_release release;
                        res = s.loadPreviewPointCloud(keep_every);
                    }
                    if (!res.first.is_valid() || !res.second.is_valid())
                        return nb::none();
                    return nb::make_tuple(PyTensor(std::move(res.first)), PyTensor(std::move(res.second))); }, nb::arg("keep_every") = 1)
            .def("compute_sharpness", [](const slam::CaptureSource& s, const size_t lens, const int max_dim, const int stride, const size_t first, const size_t stop) {
                    nb::gil_scoped_release release;
                    return s.computeSharpness(lens, max_dim, stride, first, stop); }, nb::arg("lens") = size_t(0), nb::arg("max_dim") = 364, nb::arg("stride") = 1, nb::arg("first") = size_t(0), nb::arg("stop") = SIZE_MAX)
            .def("select_frames", &slam::CaptureSource::selectFrames, nb::arg("range"), nb::arg("lens") = size_t(0), nb::call_guard<nb::gil_scoped_release>())
            .def("export_frames", [](const slam::CaptureSource& s, const io::CaptureRange& range, const std::string& output_dir, const std::string& format, const int jpeg_quality, ExtractionControl* control, const bool require_complete, const slam::CaptureMaskSpec* masks, const std::optional<bool> convert_hdr_to_sdr, const std::string& color_transform, const ClipColorTransforms& clip_color_transforms) {
                    const auto color = resolveOptionalPythonVideoColorOptions(convert_hdr_to_sdr, color_transform, clip_color_transforms);
                    slam::CaptureExportResult res;
                    size_t written_frames = 0;
                    try {
                        nb::gil_scoped_release release;
                        res = s.exportFrames(range, core::utf8_to_path(output_dir), format, jpeg_quality, [&](size_t current, size_t total) {
                                written_frames = current;
                                if (control) control->update(current, total); }, [&] { return control && control->stop.load(); }, color, require_complete, masks);
                    } catch (const std::exception& e) {
                        if (control)
                            throw partialExtractionError(e.what(), written_frames);
                        throw;
                    }
                    nb::dict d;
                    d["written_frames"] = res.written_frames;
                    d["output_dir"] = core::path_to_utf8(res.output_dir);
                    return d; }, nb::arg("range"), nb::arg("output_dir"), nb::arg("format") = "jpg", nb::arg("jpeg_quality") = 95, nb::arg("control") = nb::none(), nb::kw_only(), nb::arg("require_complete") = false, nb::arg("masks") = nb::none(), nb::arg("convert_hdr_to_sdr") = nb::none(), nb::arg("color_transform") = "", nb::arg("clip_color_transforms") = ClipColorTransforms{})
            .def("mask_range", &launchMaskRange, nb::arg("range"), nb::arg("lens") = size_t(0), nb::arg("seed_frame") = uint64_t(0), nb::arg("points") = std::vector<std::array<float, 3>>{}, nb::arg("box") = std::nullopt, nb::arg("seed_mask") = std::nullopt, nb::arg("frame_window") = std::nullopt, nb::arg("weights") = "", nb::arg("dilation") = 12, nb::arg("apply_lens_circle") = true, nb::arg("circle_radius_fraction") = std::nullopt, nb::arg("direction") = "both", nb::arg("keep_subject") = false, nb::arg("preview_mask_size") = 364, nb::arg("cache_dir") = "", nb::arg("reviewed_border_offset") = std::nullopt, nb::kw_only(), nb::arg("convert_hdr_to_sdr") = nb::none(), nb::arg("color_transform") = "", nb::arg("clip_color_transforms") = ClipColorTransforms{})
            .def("find_operator_masks", &launchOperatorMask, nb::arg("range"), nb::arg("fps") = 30.0, nb::kw_only(), nb::arg("convert_hdr_to_sdr") = nb::none(), nb::arg("color_transform") = "", nb::arg("clip_color_transforms") = ClipColorTransforms{});

        m.def(
            "open",
            [](const std::string& path, const std::string& camera_vendor, const std::stop_source* cancellation, const bool index_variable_rate) {
                const auto p = core::utf8_to_path(path);
                const auto vendor = slam::cameraVendorFromString(camera_vendor);
                nb::gil_scoped_release release;
                return slam::CaptureSource::open(p, vendor, cancellation ? cancellation->get_token() : std::stop_token{}, index_variable_rate);
            },
            nb::arg("path"), nb::arg("camera_vendor") = "auto", nb::arg("cancellation").none() = nb::none(),
            nb::kw_only(), nb::arg("index_variable_rate") = false,
            "Open a capture directory, MCAP/ROS bag recording, video, folder of videos, or image folder as a unified CaptureSource.");

        m.def(
            "open",
            [](const std::vector<std::string>& paths, const std::string& camera_vendor, const std::stop_source* cancellation, const bool index_variable_rate) {
                std::vector<std::filesystem::path> fs_paths;
                fs_paths.reserve(paths.size());
                for (const auto& s : paths)
                    fs_paths.push_back(core::utf8_to_path(s));
                const auto vendor = slam::cameraVendorFromString(camera_vendor);
                nb::gil_scoped_release release;
                return slam::CaptureSource::open(fs_paths, vendor, cancellation ? cancellation->get_token() : std::stop_token{}, index_variable_rate);
            },
            nb::arg("paths"), nb::arg("camera_vendor") = "auto", nb::arg("cancellation").none() = nb::none(),
            nb::kw_only(), nb::arg("index_variable_rate") = false,
            "Open multiple videos together as one unified multi-video CaptureSource.");

        m.def("_open_packed_fisheye", [](const std::string& path, const std::string& layout, const bool reverse_lenses) {
            const auto packed = slam::packedFisheyeFromString(layout, reverse_lenses);
            nb::gil_scoped_release release;
            return slam::CaptureSource::open(core::utf8_to_path(path), packed);
        });

        m.def("_open_equirectangular", [](const std::string& path, const std::stop_source* cancellation) {
            nb::gil_scoped_release release;
            return slam::CaptureSource::openEquirectangular(core::utf8_to_path(path), cancellation ? cancellation->get_token() : std::stop_token{}); }, nb::arg("path"), nb::arg("cancellation").none() = nb::none());

        m.def("mask_range", &launchMaskRange, nb::arg("source"), nb::arg("range"), nb::arg("lens") = size_t(0),
              nb::arg("seed_frame") = uint64_t(0), nb::arg("points") = std::vector<std::array<float, 3>>{},
              nb::arg("box") = std::nullopt, nb::arg("seed_mask") = std::nullopt,
              nb::arg("frame_window") = std::nullopt, nb::arg("weights") = "", nb::arg("dilation") = 12,
              nb::arg("apply_lens_circle") = true, nb::arg("circle_radius_fraction") = std::nullopt,
              nb::arg("direction") = "both", nb::arg("keep_subject") = false, nb::arg("preview_mask_size") = 364,
              nb::arg("cache_dir") = "", nb::arg("reviewed_border_offset") = std::nullopt, nb::kw_only(),
              nb::arg("convert_hdr_to_sdr") = nb::none(), nb::arg("color_transform") = "", nb::arg("clip_color_transforms") = ClipColorTransforms{},
              "Run bidirectional SAM 2 video-sequence masking directly on a CaptureSource + CaptureRange.");

        m.def("find_operator_masks", &launchOperatorMask, nb::arg("source"), nb::arg("range"),
              nb::arg("fps") = 30.0, nb::kw_only(), nb::arg("convert_hdr_to_sdr") = nb::none(),
              nb::arg("color_transform") = "", nb::arg("clip_color_transforms") = ClipColorTransforms{},
              "Run automatic camera-operator detection and tracking on a dual-fisheye video CaptureSource.");

        m.def(
            "load_binary_pcd",
            [](const std::string& path, const int keep_every) {
                io::BinaryPcdCloud cloud;
                {
                    nb::gil_scoped_release release;
                    cloud = io::loadTersusPreviewCloud(core::utf8_to_path(path), keep_every);
                }
                return nb::make_tuple(PyTensor(std::move(cloud.positions)), PyTensor(std::move(cloud.colors)));
            },
            nb::arg("path"), nb::arg("keep_every") = 1,
            "Load a binary PCD point cloud (x y z rgb) into LichtFeld dataset-frame positions and RGB colors.");

        m.def(
            "build_fisheye_circle_mask",
            [](const int width, const int height, const double cx, const double cy, const double radius_fraction) {
                return PyTensor(slam::buildFisheyeCircleMask(width, height, cx, cy, radius_fraction));
            },
            nb::arg("width"), nb::arg("height"), nb::arg("cx"), nb::arg("cy"), nb::arg("radius_fraction") = 0.455,
            "Build a binary CPU uint8 [height, width] circular fisheye valid-pixel mask (255=valid, 0=masked).");

        m.def(
            "tensor_from_bytes",
            [](const nb::bytes& data, const std::vector<size_t>& shape) {
                size_t total = 1;
                for (const size_t d : shape)
                    total *= d;
                if (data.size() != total)
                    throw std::invalid_argument("tensor_from_bytes: byte length does not match shape");
                auto t = core::Tensor::empty(core::TensorShape(shape), core::Device::CPU, core::DataType::UInt8);
                if (total > 0)
                    std::memcpy(t.ptr<uint8_t>(), data.c_str(), total);
                return PyTensor(std::move(t));
            },
            nb::arg("data"), nb::arg("shape"),
            "Create a CPU uint8 Tensor by copying raw bytes into the given shape.");

        m.def(
            "mask_any_nonzero",
            [](const std::optional<PyTensor>& mask) {
                return mask.has_value() && slam::maskAnyNonzeroU8(mask->tensor());
            },
            nb::arg("mask"),
            "Return True if a uint8 mask tensor contains any nonzero byte.");

        m.def(
            "point_cloud_bounds",
            [](const PyTensor& means, const double lo_pct, const double hi_pct) -> nb::object {
                std::optional<std::pair<std::array<double, 3>, std::array<double, 3>>> bounds;
                {
                    nb::gil_scoped_release release;
                    bounds = slam::computePointCloudBounds(means.tensor(), lo_pct, hi_pct);
                }
                if (!bounds)
                    return nb::none();
                const auto& [lo, hi] = *bounds;
                return nb::make_tuple(nb::make_tuple(lo[0], lo[1], lo[2]), nb::make_tuple(hi[0], hi[1], hi[2]));
            },
            nb::arg("means"), nb::arg("lo_pct") = 2.0, nb::arg("hi_pct") = 98.0,
            "Compute robust percentile 3D bounds of a finite [N, 3] point cloud tensor.");

        m.def(
            "desaturate_rgb_u8",
            [](const PyTensor& rgb, const double saturation) {
                return PyTensor(slam::desaturateRgbU8(rgb.tensor(), saturation));
            },
            nb::arg("rgb"), nb::arg("saturation") = 0.78,
            "Return a desaturated copy of a [N, 3] uint8 RGB tensor.");

        m.def(
            "build_path_ribbon",
            [](const std::vector<std::array<double, 3>>& positions,
               const std::array<int, 3>& rgb,
               const size_t max_points) -> nb::object {
                auto ribbon = slam::buildPathRibbon(positions, rgb, max_points);
                if (!ribbon)
                    return nb::none();
                return nb::make_tuple(PyTensor(std::move(ribbon->first)), PyTensor(std::move(ribbon->second)));
            },
            nb::arg("positions"), nb::arg("rgb"), nb::arg("max_points") = size_t(40000),
            "Densify a 3D trajectory polyline into point-cloud position and RGB tensors.");

        m.def(
            "estimate_rim_occluders",
            [](const std::shared_ptr<slam::CaptureSource>& source,
               const int max_dim,
               const int num_samples) -> nb::list {
                std::array<core::Tensor, 2> masks;
                if (source) {
                    nb::gil_scoped_release release;
                    masks = source->estimateRimOccluders(max_dim, num_samples);
                }
                nb::list out;
                for (size_t l = 0; l < 2; ++l)
                    out.append(masks[l].is_valid() ? nb::cast(PyTensor(std::move(masks[l]))) : nb::none());
                return out;
            },
            nb::arg("source"), nb::arg("max_dim") = 364, nb::arg("num_samples") = 20,
            "Estimate persistent near-black rim occluder masks for up to 2 lenses in a single MCAP pass.");

        m.def(
            "overlay_to_masked_u8",
            [](const PyTensor& overlay, const int out_h, const int out_w) {
                return PyTensor(slam::overlayToMaskedU8(overlay.tensor(), out_h, out_w));
            },
            nb::arg("overlay"), nb::arg("out_h"), nb::arg("out_w"),
            "Convert a SAM preview overlay tensor to uint8 [out_h, out_w] (255=masked, 0=clear).");

        m.def(
            "valid_to_masked_u8",
            [](const PyTensor& valid_mask, const int out_h, const int out_w) {
                return PyTensor(slam::validToMaskedU8(valid_mask.tensor(), out_h, out_w));
            },
            nb::arg("valid_mask"), nb::arg("out_h"), nb::arg("out_w"),
            "Invert a valid-pixel mask (255=valid, 0=masked) into a masked-pixel tensor (255=masked).");

        m.def(
            "stamp_brush_segment",
            [](PyTensor& mask, const double x0, const double y0, const double x1, const double y1,
               const double radius_px, const bool value, const std::optional<PyTensor>& clip_valid) {
                slam::stampBrushSegment(mask.tensor(), x0, y0, x1, y1, radius_px, value, optTensor(clip_valid));
            },
            nb::arg("mask"), nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"),
            nb::arg("radius_px"), nb::arg("value"), nb::arg("clip_valid") = std::nullopt,
            "Paint (value=True -> 255) or erase (value=False -> 0) a continuous brush stroke onto a CPU uint8 mask.");

        m.def(
            "combine_masks_to_valid_u8",
            [](const int h, const int w, const std::optional<PyTensor>& static_masked,
               const std::optional<PyTensor>& frame_add, const std::optional<PyTensor>& frame_erase,
               const std::optional<PyTensor>& sam_masked) {
                return PyTensor(slam::combineMasksToValidU8(h, w, optTensor(static_masked), optTensor(frame_add),
                                                            optTensor(frame_erase), optTensor(sam_masked)));
            },
            nb::arg("h"), nb::arg("w"), nb::arg("static_masked") = std::nullopt,
            nb::arg("frame_add") = std::nullopt, nb::arg("frame_erase") = std::nullopt,
            nb::arg("sam_masked") = std::nullopt,
            "Combine masked layers (255=masked) into a valid-pixel tensor (255=valid, 0=masked).");

        m.def(
            "combine_paint_masked_u8",
            [](const int h, const int w, const std::optional<PyTensor>& static_masked,
               const std::optional<PyTensor>& frame_add,
               const std::optional<PyTensor>& frame_erase) -> nb::object {
                auto res = slam::combinePaintMaskedU8(h, w, optTensor(static_masked), optTensor(frame_add),
                                                      optTensor(frame_erase));
                return res.is_valid() ? nb::cast(PyTensor(std::move(res))) : nb::none();
            },
            nb::arg("h"), nb::arg("w"), nb::arg("static_masked") = std::nullopt,
            nb::arg("frame_add") = std::nullopt, nb::arg("frame_erase") = std::nullopt,
            "Combine static paint + frame add - frame erase into a single masked-pixel tensor (255=masked).");

        m.def(
            "offset_masked_boundary_u8",
            [](const PyTensor& mask, const int offset) {
                const auto& input = mask.tensor();
                if (!input.is_valid() || input.ndim() != 2 || input.dtype() != core::DataType::UInt8 ||
                    input.numel() == 0 || offset < -6 || offset > 6)
                    throw std::invalid_argument("Expected a nonempty uint8 mask and a border offset between -6 and 6");
                if (offset == 0)
                    return PyTensor(input);
                nb::gil_scoped_release release;
                const auto shape = input.shape();
                const auto binary = input.cuda().gt(0).to(core::DataType::Float32).reshape({1, 1, static_cast<int>(shape[0]), static_cast<int>(shape[1])});
                const auto result = core::nn::offset_binary_disk(binary, offset);
                return PyTensor(result.reshape(shape).mul(255).to(core::DataType::UInt8).cpu());
            },
            nb::arg("mask"), nb::arg("offset"),
            "Expand or contract a CPU uint8 masked-pixel tensor by a signed offset.");

        m.def(
            "mask_coverage",
            [](const int h, const int w, const std::optional<PyTensor>& circle_valid,
               const std::optional<PyTensor>& occluder_masked, const std::optional<PyTensor>& sam_masked,
               const std::optional<PyTensor>& paint_masked) {
                const auto cov = slam::computeMaskCoverage(h, w, optTensor(circle_valid), optTensor(occluder_masked),
                                                           optTensor(sam_masked), optTensor(paint_masked));
                nb::dict d;
                d["rim"] = cov.rim;
                d["paint"] = cov.paint;
                d["sam"] = cov.sam;
                d["masked"] = cov.masked;
                return d;
            },
            nb::arg("h"), nb::arg("w"), nb::arg("circle_valid") = std::nullopt,
            nb::arg("occluder_masked") = std::nullopt, nb::arg("sam_masked") = std::nullopt,
            nb::arg("paint_masked") = std::nullopt,
            "Compute per-layer masked fraction inside the valid lens area.");

        m.def(
            "load_static_mask_valid_u8",
            [](const std::string& path) -> nb::object {
                auto loaded = slam::loadExternalBinaryMaskU8(core::utf8_to_path(path));
                if (!loaded)
                    return nb::none();
                return nb::cast(PyTensor(std::move(*loaded)));
            },
            nb::arg("path"),
            "Load an external binary mask image as a CPU uint8 [H, W] valid-pixel tensor (255=valid, 0=masked), or None on error.");

        m.def(
            "compose_mask_well",
            [](const PyTensor& frame_rgb,
               const std::optional<PyTensor>& circle_valid,
               const std::optional<PyTensor>& occluder_masked,
               const std::optional<PyTensor>& sam_masked,
               const std::optional<PyTensor>& paint_masked,
               const std::optional<PyTensor>& static_masked,
               const float alpha,
               const std::array<float, 3>& error_rgb,
               const std::array<float, 3>& warning_rgb,
               const bool show_overlay,
               const std::vector<std::tuple<float, float, bool>>& points,
               const std::optional<std::array<float, 4>>& box,
               const std::optional<std::tuple<float, float, float, std::string>>& cursor,
               const bool show_training_view) {
                slam::CaptureMaskWellStyle style{alpha, error_rgb, warning_rgb, show_overlay, show_training_view};
                std::optional<slam::CaptureMaskCursor> cur;
                if (cursor) {
                    const auto& [u, v, r, mode] = *cursor;
                    cur = slam::CaptureMaskCursor{u, v, r, mode == "erase"};
                }
                return PyTensor(slam::composeMaskWell(frame_rgb.tensor(), optTensor(circle_valid),
                                                      optTensor(occluder_masked), optTensor(sam_masked),
                                                      optTensor(paint_masked), optTensor(static_masked),
                                                      style, points, box, cur));
            },
            nb::arg("frame_rgb"), nb::arg("circle_valid") = std::nullopt,
            nb::arg("occluder_masked") = std::nullopt, nb::arg("sam_masked") = std::nullopt,
            nb::arg("paint_masked") = std::nullopt, nb::arg("static_masked") = std::nullopt,
            nb::arg("alpha") = 0.55f,
            nb::arg("error_rgb") = std::array<float, 3>{235.0f, 82.0f, 72.0f},
            nb::arg("warning_rgb") = std::array<float, 3>{240.0f, 178.0f, 64.0f},
            nb::arg("show_overlay") = true,
            nb::arg("points") = std::vector<std::tuple<float, float, bool>>{},
            nb::arg("box") = std::nullopt, nb::arg("cursor") = std::nullopt,
            nb::arg("show_training_view") = true,
            "Compose a uint8 RGB editing preview, optionally followed by the training view.");

        m.def(
            "render_filmstrip_lane",
            [](const std::vector<std::optional<PyTensor>>& tiles,
               const int w,
               const int h,
               const bool is_fisheye,
               const std::array<int, 3>& bg_rgb,
               const std::vector<uint8_t>& dim_cols,
               const float dim_amount) {
                std::vector<core::Tensor> raw_tiles;
                raw_tiles.reserve(tiles.size());
                for (const auto& t : tiles)
                    raw_tiles.push_back(optTensor(t));
                return PyTensor(slam::renderFilmstripLane(raw_tiles, w, h, is_fisheye, bg_rgb, dim_cols, dim_amount));
            },
            nb::arg("tiles"), nb::arg("w"), nb::arg("h"), nb::arg("is_fisheye"), nb::arg("bg_rgb"),
            nb::arg("dim_cols") = std::vector<uint8_t>{}, nb::arg("dim_amount") = 0.68f,
            "Render a filmstrip timeline lane RGBA uint8 tensor from preview frame tensors.");

        m.def(
            "render_slam_loops_lane",
            [](const int w,
               const int h,
               const double duration,
               const double ts,
               const std::vector<double>& kf_times,
               const std::vector<std::pair<double, double>>& loop_arcs,
               const std::vector<double>& loop_marks,
               const float dp_scale) {
                return PyTensor(slam::renderSlamLoopsLane(
                    w, h, duration, ts, kf_times, loop_arcs, loop_marks, dp_scale));
            },
            nb::arg("w"), nb::arg("h"), nb::arg("duration"), nb::arg("ts"),
            nb::arg("kf_times"), nb::arg("loop_arcs"), nb::arg("loop_marks"),
            nb::arg("dp_scale") = 1.0f,
            "Render the SLAM Loops & Keyframes timeline lane in native C++.");

        m.def(
            "render_slam_motion_lane",
            [](const int w,
               const int h,
               const double duration,
               const double ts,
               const std::vector<double>& times_s,
               const std::vector<double>& speeds_mps,
               const std::vector<std::pair<double, double>>& at_rest_spans,
               const double vmax,
               const float dp_scale) {
                return PyTensor(slam::renderSlamMotionLane(
                    w, h, duration, ts, times_s, speeds_mps, at_rest_spans, vmax, dp_scale));
            },
            nb::arg("w"), nb::arg("h"), nb::arg("duration"), nb::arg("ts"),
            nb::arg("times_s"), nb::arg("speeds_mps"), nb::arg("at_rest_spans"),
            nb::arg("vmax"), nb::arg("dp_scale") = 1.0f,
            "Render the SLAM Speed / Motion timeline lane in native C++.");

        m.def(
            "hdr_to_sdr_runtime_available",
            []() {
                nb::gil_scoped_release release;
                return io::video::isHdrTonemapRuntimeAvailable();
            },
            "Return whether the Vulkan/libplacebo HDR-to-SDR tone-mapping runtime can initialize.");

        m.def(
            "log_profiles",
            []() {
                nb::list out;
                for (const auto& profile : io::video::logProfiles()) {
                    nb::dict d;
                    d["id"] = std::string(profile.id);
                    d["name"] = std::string(profile.name);
                    d["approximate"] = profile.approximate;
                    out.append(d);
                }
                return out;
            },
            "Built-in camera Log conversions, usable as color_transform='builtin:<id>'. "
            "'approximate' marks an encoding whose vendor publishes no curve.");

        m.def(
            "render_slam_fit_lane",
            [](const int w,
               const int h,
               const double duration,
               const double ts,
               const std::vector<double>& trace_times,
               const std::vector<double>& trace_values,
               const double ymax,
               const double thresh,
               const float dp_scale) {
                return PyTensor(slam::renderSlamFitLane(
                    w, h, duration, ts, trace_times, trace_values, ymax, thresh, dp_scale));
            },
            nb::arg("w"), nb::arg("h"), nb::arg("duration"), nb::arg("ts"),
            nb::arg("trace_times"), nb::arg("trace_values"),
            nb::arg("ymax"), nb::arg("thresh"), nb::arg("dp_scale") = 1.0f,
            "Render the SLAM LiDAR Fit / Reprojection timeline lane in native C++.");
    }

} // namespace lfs::python
