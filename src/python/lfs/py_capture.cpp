/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "py_capture.hpp"

#include "core/capture_range.hpp"
#include "core/path_utils.hpp"
#include "py_tensor.hpp"
#include "slam/capture_mask.hpp"
#include "slam/capture_source.hpp"
#include "slam/tersus_mvp_s1.hpp"

#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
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
            const core::CaptureRange& range,
            const size_t lens,
            const uint64_t seed_frame,
            const std::vector<std::array<float, 3>>& points,
            const std::optional<std::array<float, 4>>& box,
            const std::optional<PyTensor>& seed_mask,
            const std::optional<std::pair<uint64_t, uint64_t>>& frame_window,
            const std::string& weights,
            const int dilation,
            const bool apply_lens_circle,
            const double circle_radius_fraction,
            const std::string& direction,
            const bool keep_subject,
            const int preview_mask_size,
            const std::string& cache_dir) {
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
            req.apply_lens_circle = apply_lens_circle;
            req.circle_radius_fraction = circle_radius_fraction;
            req.direction = parseDirection(direction);
            req.keep_subject = keep_subject;
            req.preview_mask_size = preview_mask_size;
            if (!cache_dir.empty())
                req.cache_dir = core::utf8_to_path(cache_dir);

            nb::gil_scoped_release release;
            return source->maskRange(range, std::move(req));
        }
        bool sampleMaskNearest(const core::Tensor& t, const int x, const int y, const int out_w, const int out_h) {
            if (!t.is_valid() || t.ndim() < 2)
                return false;
            const int th = static_cast<int>(t.shape()[0]);
            const int tw = static_cast<int>(t.shape()[1]);
            if (th <= 0 || tw <= 0)
                return false;
            const int sx = std::clamp((x * tw) / std::max(1, out_w), 0, tw - 1);
            const int sy = std::clamp((y * th) / std::max(1, out_h), 0, th - 1);
            return t.ptr<uint8_t>()[static_cast<size_t>(sy) * tw + sx] != 0;
        }

        core::Tensor toCpuU8Mask2D(const std::optional<PyTensor>& opt) {
            if (!opt || !opt->tensor().is_valid())
                return {};
            core::Tensor t = opt->tensor();
            if (t.device() != core::Device::CPU)
                t = t.cpu();
            if (t.dtype() != core::DataType::UInt8)
                t = t.to(core::DataType::UInt8);
            return t.contiguous();
        }

        bool tensorAnyNonzeroU8(const core::Tensor& t) {
            if (!t.is_valid() || t.dtype() != core::DataType::UInt8)
                return false;
            const auto c = t.device() == core::Device::CPU ? t.contiguous() : t.cpu().contiguous();
            const uint8_t* p = c.ptr<uint8_t>();
            const size_t n = c.numel();
            for (size_t i = 0; i < n; ++i) {
                if (p[i] != 0)
                    return true;
            }
            return false;
        }
    } // namespace

    void register_capture(nb::module_& m) {
        nb::class_<core::CaptureSpan>(m, "CaptureSpan", "Time interval in canonical capture seconds.")
            .def(nb::init<>())
            .def(nb::init<double, double>(), nb::arg("start") = 0.0, nb::arg("end") = -1.0)
            .def_rw("start", &core::CaptureSpan::start)
            .def_rw("end", &core::CaptureSpan::end)
            .def("__repr__", [](const core::CaptureSpan& s) {
                return "CaptureSpan(" + std::to_string(s.start) + ", " + std::to_string(s.end) + ")";
            });

        nb::enum_<core::CaptureDensityMode>(m, "CaptureDensityMode")
            .value("ALL", core::CaptureDensityMode::All)
            .value("EVERY_NTH", core::CaptureDensityMode::EveryNth)
            .value("BY_DISTANCE", core::CaptureDensityMode::ByDistance)
            .value("FPS", core::CaptureDensityMode::Fps)
            .value("SHARPEST_IN_WINDOW", core::CaptureDensityMode::SharpestInWindow);

        nb::class_<core::CaptureRange>(
            m, "CaptureRange",
            "Canonical time range, exclusions, and density rule shared by extraction, masking, and SLAM.")
            .def(nb::init<>())
            .def_rw("in_time", &core::CaptureRange::in_time)
            .def_rw("out_time", &core::CaptureRange::out_time)
            .def_rw("excluded_spans", &core::CaptureRange::excluded_spans)
            .def_rw("density", &core::CaptureRange::density)
            .def_rw("every_n", &core::CaptureRange::every_n)
            .def_rw("min_distance_m", &core::CaptureRange::min_distance_m)
            .def_rw("min_angle_deg", &core::CaptureRange::min_angle_deg)
            .def_rw("target_fps", &core::CaptureRange::target_fps)
            .def("normalize", &core::CaptureRange::normalize, nb::arg("duration") = -1.0)
            .def("set_in", &core::CaptureRange::setIn, nb::arg("time_s"), nb::arg("duration") = -1.0)
            .def("set_out", &core::CaptureRange::setOut, nb::arg("time_s"), nb::arg("duration") = -1.0)
            .def("reset", &core::CaptureRange::reset, nb::arg("duration") = -1.0)
            .def("exclude_span", &core::CaptureRange::excludeSpan,
                 nb::arg("start_s"), nb::arg("end_s"), nb::arg("duration") = -1.0)
            .def("restore_span", &core::CaptureRange::restoreSpan, nb::arg("start_s"), nb::arg("end_s"))
            .def("remove_excluded_span", &core::CaptureRange::removeExcludedSpan, nb::arg("index"))
            .def("split_or_join_at", &core::CaptureRange::splitOrJoinAt,
                 nb::arg("time_s"), nb::arg("duration"), nb::arg("cut_half_width_s") = 0.25)
            .def("kept_segments", &core::CaptureRange::keptSegments, nb::arg("duration") = -1.0)
            .def("is_time_kept", &core::CaptureRange::isTimeKept,
                 nb::arg("time_s"), nb::arg("tolerance_s") = 1e-6)
            .def("is_time_excluded", &core::CaptureRange::isTimeExcluded,
                 nb::arg("time_s"), nb::arg("tolerance_s") = 1e-6)
            .def("is_default", &core::CaptureRange::isDefault, nb::arg("duration") = -1.0)
            .def(
                "select_frame_indices",
                [](const core::CaptureRange& r,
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
            .def_rw("enable_rim_occluder", &slam::CaptureMaskSpec::enable_rim_occluder)
            .def(
                "set_static_lens_mask",
                [](slam::CaptureMaskSpec& spec, const size_t lens, const PyTensor& mask) {
                    if (lens >= 2)
                        throw std::out_of_range("lens index must be 0 or 1");
                    spec.static_lens_valid_mask[lens] = slam::normalizeBinaryMaskU8(mask.tensor());
                },
                nb::arg("lens"), nb::arg("mask"),
                "Set static per-lens valid-pixel mask (uint8 2D tensor, nonzero=valid, 0=masked).")
            .def(
                "clear_static_lens_mask",
                [](slam::CaptureMaskSpec& spec, const size_t lens) {
                    if (lens >= 2)
                        throw std::out_of_range("lens index must be 0 or 1");
                    spec.static_lens_valid_mask[lens] = {};
                },
                nb::arg("lens"))
            .def(
                "set_frame_mask",
                [](slam::CaptureMaskSpec& spec, const size_t lens, const uint64_t frame_index, const PyTensor& mask) {
                    if (lens >= 2)
                        throw std::out_of_range("lens index must be 0 or 1");
                    auto norm = slam::normalizeBinaryMaskU8(mask.tensor());
                    if (norm.is_valid())
                        spec.frame_valid_masks[lens][frame_index] = std::move(norm);
                    else
                        spec.frame_valid_masks[lens].erase(frame_index);
                },
                nb::arg("lens"), nb::arg("frame_index"), nb::arg("mask"),
                "Set per-frame valid-pixel mask (uint8 2D tensor, nonzero=valid, 0=masked).")
            .def(
                "set_frame_mask_path",
                [](slam::CaptureMaskSpec& spec, const size_t lens, const uint64_t frame_index,
                   const std::string& path) {
                    if (lens >= 2)
                        throw std::out_of_range("lens index must be 0 or 1");
                    if (path.empty())
                        spec.frame_mask_paths[lens].erase(frame_index);
                    else
                        spec.frame_mask_paths[lens][frame_index] = core::utf8_to_path(path);
                },
                nb::arg("lens"), nb::arg("frame_index"), nb::arg("path"))
            .def(
                "clear_frame_masks",
                [](slam::CaptureMaskSpec& spec, const size_t lens) {
                    if (lens >= 2)
                        throw std::out_of_range("lens index must be 0 or 1");
                    spec.frame_valid_masks[lens].clear();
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
            .def_prop_ro("has_external_masks", &slam::CaptureMaskSpec::hasExternalMasks)
            .def(
                "frame_mask_count",
                [](const slam::CaptureMaskSpec& spec, const size_t lens) -> size_t {
                    if (lens >= 2)
                        return 0;
                    return std::max(spec.frame_valid_masks[lens].size(), spec.frame_mask_paths[lens].size());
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
            .def("populate_mask_spec", &slam::CaptureMaskRangeJob::populateMaskSpec, nb::arg("spec"));

        nb::class_<slam::CaptureSource>(
            m, "CaptureSource",
            "Unified random-access capture source over MCAP, video, dual-fisheye recordings, and image folders.")
            .def_prop_ro("kind", [](const slam::CaptureSource& s) { return std::string(slam::captureSourceKindName(s.kind())); })
            .def_prop_ro("path", [](const slam::CaptureSource& s) { return core::path_to_utf8(s.path()); })
            .def_prop_ro("duration", &slam::CaptureSource::duration)
            .def_prop_ro("lens_count", &slam::CaptureSource::lensCount)
            .def_prop_ro("start_time_ns", &slam::CaptureSource::startTimeNs)
            .def_prop_ro("has_preview_point_cloud", &slam::CaptureSource::hasPreviewPointCloud)
            .def_prop_ro("preview_point_cloud_path", [](const slam::CaptureSource& s) {
                return s.previewPointCloudPath().empty() ? std::string{} : core::path_to_utf8(s.previewPointCloudPath());
            })
            .def("metadata", [](const slam::CaptureSource& s) {
                return jsonToPython(nlohmann::json::parse(s.metadataJson()));
            })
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
                    out.append(d);
                }
                return out;
            })
            .def("frame_count", &slam::CaptureSource::frameCount, nb::arg("lens") = size_t(0))
            .def("frame_time", &slam::CaptureSource::frameTime, nb::arg("lens"), nb::arg("frame_index"))
            .def("frame_times", &slam::CaptureSource::frameTimes, nb::arg("lens") = size_t(0))
            .def("nearest_frame", &slam::CaptureSource::nearestFrame, nb::arg("lens"), nb::arg("time_s"))
            .def("capture_time", &slam::CaptureSource::captureTime, nb::arg("raw_timestamp_ns"))
            .def("read_encoded", [](const slam::CaptureSource& s, const size_t lens, const size_t frame_index) {
                    std::vector<uint8_t> data;
                    {
                        nb::gil_scoped_release release;
                        data = s.readEncoded(lens, frame_index);
                    }
                    return nb::bytes(reinterpret_cast<const char*>(data.data()), data.size()); }, nb::arg("lens"), nb::arg("frame_index"))
            .def("read_preview", [](const slam::CaptureSource& s, const size_t lens, const size_t frame_index, const int max_dim) -> nb::object {
                    core::Tensor img;
                    {
                        nb::gil_scoped_release release;
                        img = s.readPreview(lens, frame_index, max_dim);
                    }
                    return img.is_valid() ? nb::cast(PyTensor(std::move(img))) : nb::none(); }, nb::arg("lens"), nb::arg("frame_index"), nb::arg("max_dim") = 364)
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
            .def("compute_sharpness", [](const slam::CaptureSource& s, const size_t lens, const int max_dim, const int stride) {
                    nb::gil_scoped_release release;
                    return s.computeSharpness(lens, max_dim, stride); }, nb::arg("lens") = size_t(0), nb::arg("max_dim") = 364, nb::arg("stride") = 1)
            .def("export_frames", [](const slam::CaptureSource& s, const core::CaptureRange& range, const std::string& output_dir, const std::string& format, const int jpeg_quality) {
                    slam::CaptureExportResult res;
                    {
                        nb::gil_scoped_release release;
                        res = s.exportFrames(range, core::utf8_to_path(output_dir), format, jpeg_quality);
                    }
                    nb::dict d;
                    d["written_frames"] = res.written_frames;
                    d["output_dir"] = core::path_to_utf8(res.output_dir);
                    return d; }, nb::arg("range"), nb::arg("output_dir"), nb::arg("format") = "jpg", nb::arg("jpeg_quality") = 95)
            .def("mask_range", &launchMaskRange, nb::arg("range"), nb::arg("lens") = size_t(0), nb::arg("seed_frame") = uint64_t(0), nb::arg("points") = std::vector<std::array<float, 3>>{}, nb::arg("box") = std::nullopt, nb::arg("seed_mask") = std::nullopt, nb::arg("frame_window") = std::nullopt, nb::arg("weights") = "", nb::arg("dilation") = 12, nb::arg("apply_lens_circle") = true, nb::arg("circle_radius_fraction") = 0.455, nb::arg("direction") = "both", nb::arg("keep_subject") = false, nb::arg("preview_mask_size") = 364, nb::arg("cache_dir") = "");

        m.def(
            "open",
            [](const std::string& path, const std::string& camera_vendor) {
                const auto p = core::utf8_to_path(path);
                const auto vendor = slam::cameraVendorFromString(camera_vendor);
                nb::gil_scoped_release release;
                return slam::CaptureSource::open(p, vendor);
            },
            nb::arg("path"), nb::arg("camera_vendor") = "auto",
            "Open a capture directory, MCAP recording, video, or image folder as a unified CaptureSource.");

        m.def(
            "mask_range", &launchMaskRange,
            nb::arg("source"),
            nb::arg("range"),
            nb::arg("lens") = size_t(0),
            nb::arg("seed_frame") = uint64_t(0),
            nb::arg("points") = std::vector<std::array<float, 3>>{},
            nb::arg("box") = std::nullopt,
            nb::arg("seed_mask") = std::nullopt,
            nb::arg("frame_window") = std::nullopt,
            nb::arg("weights") = "",
            nb::arg("dilation") = 12,
            nb::arg("apply_lens_circle") = true,
            nb::arg("circle_radius_fraction") = 0.455,
            nb::arg("direction") = "both",
            nb::arg("keep_subject") = false,
            nb::arg("preview_mask_size") = 364,
            nb::arg("cache_dir") = "",
            "Run bidirectional SAM 2 video-sequence masking directly on a CaptureSource + CaptureRange.");

        m.def(
            "load_binary_pcd",
            [](const std::string& path, const int keep_every) {
                slam::BinaryPcdCloud cloud;
                {
                    nb::gil_scoped_release release;
                    cloud = slam::loadBinaryPcd(core::utf8_to_path(path), keep_every);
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
            nb::arg("width"), nb::arg("height"), nb::arg("cx"), nb::arg("cy"),
            nb::arg("radius_fraction") = 0.455,
            "Build a binary CPU uint8 [height, width] circular fisheye valid-pixel mask (255=valid, 0=masked).");

        m.def(
            "tensor_from_bytes",
            [](const nb::bytes& data, const std::vector<size_t>& shape) {
                size_t total = 1;
                for (size_t d : shape)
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
                return mask.has_value() && tensorAnyNonzeroU8(mask->tensor());
            },
            nb::arg("mask"),
            "Return True if a uint8 mask tensor contains any nonzero byte.");

        m.def(
            "point_cloud_bounds",
            [](const PyTensor& means, const double lo_pct, const double hi_pct) -> nb::object {
                core::Tensor cpu = means.tensor();
                if (!cpu.is_valid() || cpu.ndim() != 2 || cpu.shape()[1] != 3 || cpu.shape()[0] < 10)
                    return nb::none();
                {
                    nb::gil_scoped_release release;
                    if (cpu.device() != core::Device::CPU)
                        cpu = cpu.cpu();
                    if (cpu.dtype() != core::DataType::Float32)
                        cpu = cpu.to(core::DataType::Float32);
                    cpu = cpu.contiguous();
                }
                const size_t n = cpu.shape()[0];
                const size_t step = n > 400000 ? (n / 400000) : 1;
                const float* p = cpu.ptr<float>();
                std::vector<float> xs, ys, zs;
                xs.reserve(n / step + 1);
                ys.reserve(n / step + 1);
                zs.reserve(n / step + 1);
                for (size_t i = 0; i < n; i += step) {
                    const float x = p[3 * i + 0], y = p[3 * i + 1], z = p[3 * i + 2];
                    if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                        xs.push_back(x);
                        ys.push_back(y);
                        zs.push_back(z);
                    }
                }
                if (xs.size() < 10)
                    return nb::none();
                auto pct = [](std::vector<float>& v, const double q) {
                    const size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::clamp(q, 0.0, 100.0) * 0.01 * double(v.size() - 1)));
                    std::nth_element(v.begin(), v.begin() + idx, v.end());
                    return double(v[idx]);
                };
                const auto lo = nb::make_tuple(pct(xs, lo_pct), pct(ys, lo_pct), pct(zs, lo_pct));
                const auto hi = nb::make_tuple(pct(xs, hi_pct), pct(ys, hi_pct), pct(zs, hi_pct));
                return nb::make_tuple(lo, hi);
            },
            nb::arg("means"), nb::arg("lo_pct") = 2.0, nb::arg("hi_pct") = 98.0,
            "Compute robust percentile 3D bounds of a finite [N, 3] point cloud tensor.");

        m.def(
            "desaturate_rgb_u8",
            [](const PyTensor& rgb, const double saturation) {
                core::Tensor cpu = rgb.tensor();
                if (!cpu.is_valid() || cpu.ndim() != 2 || cpu.shape()[1] != 3)
                    return rgb;
                if (cpu.device() != core::Device::CPU)
                    cpu = cpu.cpu();
                if (cpu.dtype() != core::DataType::UInt8)
                    cpu = cpu.to(core::DataType::UInt8);
                cpu = cpu.contiguous();
                auto out = core::Tensor::empty(cpu.shape(), core::Device::CPU, core::DataType::UInt8);
                const uint8_t* src = cpu.ptr<uint8_t>();
                uint8_t* dst = out.ptr<uint8_t>();
                const size_t n = cpu.shape()[0];
                const float sat = static_cast<float>(saturation);
                for (size_t i = 0; i < n; ++i) {
                    const float r = src[3 * i + 0], g = src[3 * i + 1], b = src[3 * i + 2];
                    const float m = (r + g + b) * (1.0f / 3.0f);
                    dst[3 * i + 0] = static_cast<uint8_t>(std::clamp(std::lround(m + (r - m) * sat), 0L, 255L));
                    dst[3 * i + 1] = static_cast<uint8_t>(std::clamp(std::lround(m + (g - m) * sat), 0L, 255L));
                    dst[3 * i + 2] = static_cast<uint8_t>(std::clamp(std::lround(m + (b - m) * sat), 0L, 255L));
                }
                return PyTensor(std::move(out));
            },
            nb::arg("rgb"), nb::arg("saturation") = 0.78,
            "Return a desaturated copy of a [N, 3] uint8 RGB tensor.");

        m.def(
            "build_path_ribbon",
            [](const std::vector<std::array<double, 3>>& positions,
               const std::array<int, 3>& rgb,
               const size_t max_points) -> nb::object {
                if (positions.size() < 2)
                    return nb::none();
                std::vector<double> arc(positions.size(), 0.0);
                for (size_t i = 1; i < positions.size(); ++i) {
                    const double dx = positions[i][0] - positions[i - 1][0];
                    const double dy = positions[i][1] - positions[i - 1][1];
                    const double dz = positions[i][2] - positions[i - 1][2];
                    arc[i] = arc[i - 1] + std::sqrt(dx * dx + dy * dy + dz * dz);
                }
                const double total = arc.back();
                const size_t n = total <= 1e-6
                                     ? positions.size()
                                     : std::min(max_points, std::max<size_t>(2000, static_cast<size_t>(total / 0.01)));
                auto pos_t = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::Float32);
                auto col_t = core::Tensor::empty({n, 3}, core::Device::CPU, core::DataType::UInt8);
                float* pp = pos_t.ptr<float>();
                uint8_t* cp = col_t.ptr<uint8_t>();
                const uint8_t cr = static_cast<uint8_t>(std::clamp(rgb[0], 0, 255));
                const uint8_t cg = static_cast<uint8_t>(std::clamp(rgb[1], 0, 255));
                const uint8_t cb = static_cast<uint8_t>(std::clamp(rgb[2], 0, 255));
                size_t seg = 0;
                for (size_t k = 0; k < n; ++k) {
                    const double target = n > 1 ? (total * double(k) / double(n - 1)) : 0.0;
                    while (seg + 2 < arc.size() && arc[seg + 1] < target)
                        ++seg;
                    const double span = arc[seg + 1] - arc[seg];
                    const double u = span > 1e-9 ? std::clamp((target - arc[seg]) / span, 0.0, 1.0) : 0.0;
                    for (int d = 0; d < 3; ++d)
                        pp[3 * k + d] = static_cast<float>(positions[seg][d] + (positions[seg + 1][d] - positions[seg][d]) * u);
                    cp[3 * k + 0] = cr;
                    cp[3 * k + 1] = cg;
                    cp[3 * k + 2] = cb;
                }
                return nb::make_tuple(PyTensor(std::move(pos_t)), PyTensor(std::move(col_t)));
            },
            nb::arg("positions"), nb::arg("rgb"), nb::arg("max_points") = size_t(40000),
            "Densify a 3D trajectory polyline into point-cloud position and RGB tensors.");

        m.def(
            "estimate_rim_occluders",
            [](const std::shared_ptr<slam::CaptureSource>& source,
               const int max_dim,
               const int num_samples) -> nb::list {
                nb::list out;
                if (!source) {
                    out.append(nb::none());
                    out.append(nb::none());
                    return out;
                }
                const auto lenses = source->lenses();
                const size_t lc = std::min<size_t>(2, lenses.size());
                const size_t fc0 = lc > 0 ? source->frameCount(0) : 0;
                if (lc == 0 || fc0 < 10) {
                    out.append(nb::none());
                    out.append(nb::none());
                    return out;
                }

                std::array<core::Tensor, 2> masks;
                {
                    nb::gil_scoped_release release;
                    const int count = std::min<int>(num_samples, static_cast<int>(fc0));
                    std::array<std::vector<core::Tensor>, 2> previews;
                    for (size_t l = 0; l < lc; ++l)
                        previews[l].reserve(count);
                    // Read both lenses at each sampled frame index together so dual-lens MCAP frames
                    // share the exact same decompressed zstd chunk in McapRandomReader's LRU cache.
                    for (int k = 0; k < count; ++k) {
                        const size_t idx = count > 1
                                               ? static_cast<size_t>(std::llround(double(k) * double(fc0 - 1) / double(count - 1)))
                                               : 0;
                        for (size_t l = 0; l < lc; ++l) {
                            const size_t lfc = source->frameCount(l);
                            if (lfc == 0)
                                continue;
                            const size_t lidx = std::min(idx, lfc - 1);
                            auto img = source->readPreview(l, lidx, max_dim);
                            if (img.is_valid() && img.ndim() == 3 && img.shape()[2] >= 3)
                                previews[l].push_back(img.cpu().contiguous());
                        }
                    }

                    for (size_t l = 0; l < lc; ++l) {
                        const auto& L = lenses[l];
                        if (previews[l].size() < 10 || L.width <= 0 || L.height <= 0)
                            continue;
                        const int lh = static_cast<int>(previews[l][0].shape()[0]);
                        const int lw = static_cast<int>(previews[l][0].shape()[1]);
                        const size_t n_px = static_cast<size_t>(lh) * lw;
                        const size_t m = previews[l].size();
                        const double cxl = L.cx * double(lw) / double(L.width);
                        const double cyl = L.cy * double(lh) / double(L.height);
                        const double max_r = 0.455 * double(std::min(lw, lh));
                        const double min_r = 0.28 * double(std::min(lw, lh));

                        std::vector<uint8_t> occ(n_px, 0);
                        std::vector<uint8_t> keep(n_px, 0);
                        std::vector<float> lums(m);
                        const int y_min = static_cast<int>(0.32 * lh);
                        const int y_mid = static_cast<int>(0.45 * lh);
                        const int x_lo = static_cast<int>(0.16 * lw);
                        const int x_hi = static_cast<int>(0.84 * lw);

                        for (int y = y_min; y < lh; ++y) {
                            for (int x = 0; x < lw; ++x) {
                                if (y < y_mid && x >= x_lo && x < x_hi)
                                    continue;
                                const double r = std::hypot(double(x) - cxl, double(y) - cyl);
                                if (r > max_r || r < min_r)
                                    continue;
                                double sum = 0.0;
                                for (size_t s = 0; s < m; ++s) {
                                    const uint8_t* p =
                                        previews[l][s].ptr<uint8_t>() + (static_cast<size_t>(y) * lw + x) * 3;
                                    const float lum = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
                                    lums[s] = lum;
                                    sum += lum;
                                }
                                const double mean = sum / double(m);
                                double var = 0.0;
                                for (float lum : lums)
                                    var += (lum - mean) * (lum - mean);
                                const double sd = std::sqrt(var / double(m));
                                const size_t p75_idx = (m * 3) / 4;
                                std::nth_element(lums.begin(), lums.begin() + p75_idx, lums.end());
                                if (lums[p75_idx] < 32.0f && sd < 14.0) {
                                    const size_t idx = static_cast<size_t>(y) * lw + x;
                                    occ[idx] = 1;
                                    if (r >= max_r - 8.0)
                                        keep[idx] = 1;
                                }
                            }
                        }

                        std::vector<size_t> queue;
                        queue.reserve(n_px / 8);
                        for (size_t i = 0; i < n_px; ++i)
                            if (keep[i])
                                queue.push_back(i);
                        size_t head = 0;
                        while (head < queue.size()) {
                            const size_t cur = queue[head++];
                            const int cx_i = static_cast<int>(cur % lw);
                            const int cy_i = static_cast<int>(cur / lw);
                            const int dx[4] = {-1, 1, 0, 0};
                            const int dy[4] = {0, 0, -1, 1};
                            for (int k = 0; k < 4; ++k) {
                                const int nx = cx_i + dx[k], ny = cy_i + dy[k];
                                if (nx < 0 || nx >= lw || ny < y_min || ny >= lh)
                                    continue;
                                const size_t nidx = static_cast<size_t>(ny) * lw + nx;
                                if (occ[nidx] && !keep[nidx]) {
                                    keep[nidx] = 1;
                                    queue.push_back(nidx);
                                }
                            }
                        }

                        auto out_mask = core::Tensor::zeros({size_t(lh), size_t(lw)}, core::Device::CPU, core::DataType::UInt8);
                        uint8_t* dst = out_mask.ptr<uint8_t>();
                        for (int y = 0; y < lh; ++y) {
                            for (int x = 0; x < lw; ++x) {
                                if (!keep[static_cast<size_t>(y) * lw + x])
                                    continue;
                                for (int dy = -3; dy <= 3; ++dy) {
                                    const int ny = y + dy;
                                    if (ny < 0 || ny >= lh)
                                        continue;
                                    for (int dx = -3; dx <= 3; ++dx) {
                                        const int nx = x + dx;
                                        if (nx >= 0 && nx < lw)
                                            dst[static_cast<size_t>(ny) * lw + nx] = 255;
                                    }
                                }
                            }
                        }
                        masks[l] = std::move(out_mask);
                    }
                }
                for (size_t l = 0; l < 2; ++l)
                    out.append(masks[l].is_valid() ? nb::cast(PyTensor(std::move(masks[l]))) : nb::none());
                return out;
            },
            nb::arg("source"), nb::arg("max_dim") = 364, nb::arg("num_samples") = 20,
            "Estimate persistent near-black rim occluder masks for up to 2 lenses in a single MCAP pass.");

        m.def(
            "estimate_rim_occluder",
            [](const std::shared_ptr<slam::CaptureSource>& source,
               const size_t lens,
               const int max_dim,
               const int num_samples) -> nb::object {
                if (!source)
                    return nb::none();
                const auto lenses = source->lenses();
                if (lens >= lenses.size())
                    return nb::none();
                const auto& L = lenses[lens];
                const size_t fc = source->frameCount(lens);
                if (fc < 10 || L.width <= 0 || L.height <= 0)
                    return nb::none();
                core::Tensor out_mask;
                {
                    nb::gil_scoped_release release;
                    const int count = std::min<int>(num_samples, static_cast<int>(fc));
                    std::vector<core::Tensor> previews;
                    previews.reserve(count);
                    for (int k = 0; k < count; ++k) {
                        const size_t idx = count > 1 ? static_cast<size_t>(std::llround(double(k) * double(fc - 1) / double(count - 1))) : 0;
                        auto img = source->readPreview(lens, idx, max_dim);
                        if (img.is_valid() && img.ndim() == 3 && img.shape()[2] >= 3)
                            previews.push_back(img.cpu().contiguous());
                    }
                    if (previews.size() < 10)
                        return nb::none();
                    const int lh = static_cast<int>(previews[0].shape()[0]);
                    const int lw = static_cast<int>(previews[0].shape()[1]);
                    const size_t n_px = static_cast<size_t>(lh) * lw;
                    const size_t m = previews.size();
                    const double cxl = L.cx * double(lw) / double(L.width);
                    const double cyl = L.cy * double(lh) / double(L.height);
                    const double max_r = 0.455 * double(std::min(lw, lh));
                    const double min_r = 0.28 * double(std::min(lw, lh));

                    std::vector<uint8_t> occ(n_px, 0);
                    std::vector<uint8_t> keep(n_px, 0);
                    std::vector<float> lums(m);
                    const int y_min = static_cast<int>(0.32 * lh);
                    const int y_mid = static_cast<int>(0.45 * lh);
                    const int x_lo = static_cast<int>(0.16 * lw);
                    const int x_hi = static_cast<int>(0.84 * lw);

                    for (int y = y_min; y < lh; ++y) {
                        for (int x = 0; x < lw; ++x) {
                            if (y < y_mid && x >= x_lo && x < x_hi)
                                continue;
                            const double r = std::hypot(double(x) - cxl, double(y) - cyl);
                            if (r > max_r || r < min_r)
                                continue;
                            double sum = 0.0;
                            for (size_t s = 0; s < m; ++s) {
                                const uint8_t* p = previews[s].ptr<uint8_t>() + (static_cast<size_t>(y) * lw + x) * 3;
                                const float l = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
                                lums[s] = l;
                                sum += l;
                            }
                            const double mean = sum / double(m);
                            double var = 0.0;
                            for (float l : lums)
                                var += (l - mean) * (l - mean);
                            const double sd = std::sqrt(var / double(m));
                            const size_t p75_idx = (m * 3) / 4;
                            std::nth_element(lums.begin(), lums.begin() + p75_idx, lums.end());
                            if (lums[p75_idx] < 32.0f && sd < 14.0) {
                                const size_t idx = static_cast<size_t>(y) * lw + x;
                                occ[idx] = 1;
                                if (r >= max_r - 8.0)
                                    keep[idx] = 1;
                            }
                        }
                    }

                    // BFS flood-fill from rim seeds
                    std::vector<size_t> queue;
                    queue.reserve(n_px / 8);
                    for (size_t i = 0; i < n_px; ++i)
                        if (keep[i])
                            queue.push_back(i);
                    size_t head = 0;
                    while (head < queue.size()) {
                        const size_t cur = queue[head++];
                        const int cx_i = static_cast<int>(cur % lw);
                        const int cy_i = static_cast<int>(cur / lw);
                        const int dx[4] = {-1, 1, 0, 0};
                        const int dy[4] = {0, 0, -1, 1};
                        for (int k = 0; k < 4; ++k) {
                            const int nx = cx_i + dx[k], ny = cy_i + dy[k];
                            if (nx < 0 || nx >= lw || ny < y_min || ny >= lh)
                                continue;
                            const size_t nidx = static_cast<size_t>(ny) * lw + nx;
                            if (occ[nidx] && !keep[nidx]) {
                                keep[nidx] = 1;
                                queue.push_back(nidx);
                            }
                        }
                    }

                    // 3px dilation -> uint8 [lh, lw] (255 = occluded)
                    out_mask = core::Tensor::zeros({size_t(lh), size_t(lw)}, core::Device::CPU, core::DataType::UInt8);
                    uint8_t* dst = out_mask.ptr<uint8_t>();
                    for (int y = 0; y < lh; ++y) {
                        for (int x = 0; x < lw; ++x) {
                            if (!keep[static_cast<size_t>(y) * lw + x])
                                continue;
                            for (int dy = -3; dy <= 3; ++dy) {
                                const int ny = y + dy;
                                if (ny < 0 || ny >= lh)
                                    continue;
                                for (int dx = -3; dx <= 3; ++dx) {
                                    const int nx = x + dx;
                                    if (nx >= 0 && nx < lw)
                                        dst[static_cast<size_t>(ny) * lw + nx] = 255;
                                }
                            }
                        }
                    }
                }
                return out_mask.is_valid() ? nb::cast(PyTensor(std::move(out_mask))) : nb::none();
            },
            nb::arg("source"), nb::arg("lens"), nb::arg("max_dim") = 364, nb::arg("num_samples") = 40,
            "Estimate persistent near-black rim occluder mask (255=occluded, 0=clear) for a fisheye lens.");

        m.def(
            "overlay_to_masked_u8",
            [](const PyTensor& overlay, const int out_h, const int out_w) {
                core::Tensor cpu = overlay.tensor();
                if (cpu.device() != core::Device::CPU)
                    cpu = cpu.cpu();
                cpu = cpu.contiguous();
                auto out = core::Tensor::zeros({size_t(out_h), size_t(out_w)}, core::Device::CPU, core::DataType::UInt8);
                if (!cpu.is_valid() || cpu.ndim() < 2)
                    return PyTensor(std::move(out));
                const int sh = static_cast<int>(cpu.shape()[0]);
                const int sw = static_cast<int>(cpu.shape()[1]);
                const int sc = cpu.ndim() >= 3 ? static_cast<int>(cpu.shape()[2]) : 1;
                if (sh <= 0 || sw <= 0)
                    return PyTensor(std::move(out));
                uint8_t* dst = out.ptr<uint8_t>();
                const bool is_u8 = cpu.dtype() == core::DataType::UInt8;
                const core::Tensor fcpu = is_u8 ? core::Tensor{} : cpu.to(core::DataType::Float32).contiguous();
                const uint8_t* u8p = is_u8 ? cpu.ptr<uint8_t>() : nullptr;
                const float* fp = is_u8 ? nullptr : fcpu.ptr<float>();
                float max_val = 0.0f;
                if (!is_u8) {
                    const size_t total = fcpu.numel();
                    for (size_t i = 0; i < total; ++i)
                        max_val = std::max(max_val, fp[i]);
                }
                const float thresh = is_u8 ? 127.5f : (max_val > 1.5f ? 127.5f : 0.5f);
                for (int y = 0; y < out_h; ++y) {
                    const int sy = std::clamp((y * sh) / std::max(1, out_h), 0, sh - 1);
                    for (int x = 0; x < out_w; ++x) {
                        const int sx = std::clamp((x * sw) / std::max(1, out_w), 0, sw - 1);
                        const size_t base = (static_cast<size_t>(sy) * sw + sx) * sc;
                        float val = 0.0f;
                        if (sc == 4) {
                            val = is_u8 ? float(u8p[base + 3]) : fp[base + 3];
                        } else if (sc > 1) {
                            for (int c = 0; c < sc; ++c)
                                val = std::max(val, is_u8 ? float(u8p[base + c]) : fp[base + c]);
                        } else {
                            val = is_u8 ? float(u8p[base]) : fp[base];
                        }
                        if (val > thresh)
                            dst[static_cast<size_t>(y) * out_w + x] = 255;
                    }
                }
                return PyTensor(std::move(out));
            },
            nb::arg("overlay"), nb::arg("out_h"), nb::arg("out_w"),
            "Convert a SAM preview overlay tensor to uint8 [out_h, out_w] (255=masked, 0=clear).");

        m.def(
            "valid_to_masked_u8",
            [](const PyTensor& valid_mask, const int out_h, const int out_w) {
                core::Tensor cpu = valid_mask.tensor();
                if (cpu.device() != core::Device::CPU)
                    cpu = cpu.cpu();
                if (cpu.dtype() != core::DataType::UInt8)
                    cpu = cpu.to(core::DataType::UInt8);
                cpu = cpu.contiguous();
                auto out = core::Tensor::zeros({size_t(out_h), size_t(out_w)}, core::Device::CPU, core::DataType::UInt8);
                if (!cpu.is_valid() || cpu.ndim() < 2)
                    return PyTensor(std::move(out));
                const int sh = static_cast<int>(cpu.shape()[0]);
                const int sw = static_cast<int>(cpu.shape()[1]);
                const int sc = cpu.ndim() >= 3 ? static_cast<int>(cpu.shape()[2]) : 1;
                const uint8_t* src = cpu.ptr<uint8_t>();
                uint8_t* dst = out.ptr<uint8_t>();
                for (int y = 0; y < out_h; ++y) {
                    const int sy = std::clamp((y * sh) / std::max(1, out_h), 0, sh - 1);
                    for (int x = 0; x < out_w; ++x) {
                        const int sx = std::clamp((x * sw) / std::max(1, out_w), 0, sw - 1);
                        if (src[(static_cast<size_t>(sy) * sw + sx) * sc] < 128)
                            dst[static_cast<size_t>(y) * out_w + x] = 255;
                    }
                }
                return PyTensor(std::move(out));
            },
            nb::arg("valid_mask"), nb::arg("out_h"), nb::arg("out_w"),
            "Invert a valid-pixel mask (255=valid, 0=masked) into a masked-pixel tensor (255=masked).");

        m.def(
            "stamp_brush_segment",
            [](PyTensor& mask,
               const double x0, const double y0, const double x1, const double y1,
               const double radius_px, const bool value,
               const std::optional<PyTensor>& clip_valid) {
                auto& t = mask.tensor();
                if (!t.is_valid() || t.device() != core::Device::CPU || t.dtype() != core::DataType::UInt8 || t.ndim() != 2)
                    throw std::invalid_argument("stamp_brush_segment: mask must be a CPU uint8 [H, W] tensor");
                const int h = static_cast<int>(t.shape()[0]);
                const int w = static_cast<int>(t.shape()[1]);
                uint8_t* dst = t.ptr<uint8_t>();
                const core::Tensor clip = toCpuU8Mask2D(clip_valid);
                const bool has_clip = clip.is_valid();
                const double r = std::max(1.0, radius_px);
                const double r2 = r * r;
                const int ri = static_cast<int>(std::ceil(r));
                const double dist = std::hypot(x1 - x0, y1 - y0);
                const int steps = std::max(1, static_cast<int>(std::ceil(dist / std::max(1.0, r / 3.0))));
                const uint8_t fill = value ? 255 : 0;
                for (int k = 0; k <= steps; ++k) {
                    const double u = double(k) / double(steps);
                    const int cx = static_cast<int>(std::lround(x0 + (x1 - x0) * u));
                    const int cy = static_cast<int>(std::lround(y0 + (y1 - y0) * u));
                    const int sy0 = std::max(0, cy - ri);
                    const int sy1 = std::min(h, cy + ri + 1);
                    const int sx0 = std::max(0, cx - ri);
                    const int sx1 = std::min(w, cx + ri + 1);
                    for (int y = sy0; y < sy1; ++y) {
                        const double dy = double(y - cy);
                        for (int x = sx0; x < sx1; ++x) {
                            const double dx = double(x - cx);
                            if (dx * dx + dy * dy > r2)
                                continue;
                            if (has_clip && !sampleMaskNearest(clip, x, y, w, h))
                                continue;
                            dst[static_cast<size_t>(y) * w + x] = fill;
                        }
                    }
                }
            },
            nb::arg("mask"), nb::arg("x0"), nb::arg("y0"), nb::arg("x1"), nb::arg("y1"),
            nb::arg("radius_px"), nb::arg("value"), nb::arg("clip_valid") = std::nullopt,
            "Paint (value=True -> 255) or erase (value=False -> 0) a continuous brush stroke onto a CPU uint8 mask.");

        m.def(
            "combine_masks_to_valid_u8",
            [](const int h, const int w,
               const std::optional<PyTensor>& static_masked,
               const std::optional<PyTensor>& frame_add,
               const std::optional<PyTensor>& frame_erase,
               const std::optional<PyTensor>& sam_masked) {
                const core::Tensor st = toCpuU8Mask2D(static_masked);
                const core::Tensor add = toCpuU8Mask2D(frame_add);
                const core::Tensor er = toCpuU8Mask2D(frame_erase);
                const core::Tensor sam = toCpuU8Mask2D(sam_masked);
                auto out = core::Tensor::full({size_t(h), size_t(w)}, 255.0f, core::Device::CPU, core::DataType::UInt8);
                uint8_t* dst = out.ptr<uint8_t>();
                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x) {
                        bool m = false;
                        if (st.is_valid() && sampleMaskNearest(st, x, y, w, h))
                            m = true;
                        if (sam.is_valid() && sampleMaskNearest(sam, x, y, w, h))
                            m = true;
                        if (add.is_valid() && sampleMaskNearest(add, x, y, w, h))
                            m = true;
                        if (er.is_valid() && sampleMaskNearest(er, x, y, w, h))
                            m = false;
                        if (m)
                            dst[static_cast<size_t>(y) * w + x] = 0;
                    }
                }
                return PyTensor(std::move(out));
            },
            nb::arg("h"), nb::arg("w"),
            nb::arg("static_masked") = std::nullopt,
            nb::arg("frame_add") = std::nullopt,
            nb::arg("frame_erase") = std::nullopt,
            nb::arg("sam_masked") = std::nullopt,
            "Combine masked layers (255=masked) into a valid-pixel tensor (255=valid, 0=masked).");

        m.def(
            "combine_paint_masked_u8",
            [](const int h, const int w,
               const std::optional<PyTensor>& static_masked,
               const std::optional<PyTensor>& frame_add,
               const std::optional<PyTensor>& frame_erase) -> nb::object {
                const core::Tensor st = toCpuU8Mask2D(static_masked);
                const core::Tensor add = toCpuU8Mask2D(frame_add);
                const core::Tensor er = toCpuU8Mask2D(frame_erase);
                if (!st.is_valid() && !add.is_valid())
                    return nb::none();
                auto out = core::Tensor::zeros({size_t(h), size_t(w)}, core::Device::CPU, core::DataType::UInt8);
                uint8_t* dst = out.ptr<uint8_t>();
                bool any = false;
                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x) {
                        bool m = (st.is_valid() && sampleMaskNearest(st, x, y, w, h)) ||
                                 (add.is_valid() && sampleMaskNearest(add, x, y, w, h));
                        if (er.is_valid() && sampleMaskNearest(er, x, y, w, h))
                            m = false;
                        if (m) {
                            dst[static_cast<size_t>(y) * w + x] = 255;
                            any = true;
                        }
                    }
                }
                return any ? nb::cast(PyTensor(std::move(out))) : nb::none();
            },
            nb::arg("h"), nb::arg("w"),
            nb::arg("static_masked") = std::nullopt,
            nb::arg("frame_add") = std::nullopt,
            nb::arg("frame_erase") = std::nullopt,
            "Combine static paint + frame add - frame erase into a single masked-pixel tensor (255=masked).");

        m.def(
            "mask_coverage",
            [](const int h, const int w,
               const std::optional<PyTensor>& circle_valid,
               const std::optional<PyTensor>& occluder_masked,
               const std::optional<PyTensor>& sam_masked,
               const std::optional<PyTensor>& paint_masked) {
                const core::Tensor circ = toCpuU8Mask2D(circle_valid);
                const core::Tensor occ = toCpuU8Mask2D(occluder_masked);
                const core::Tensor sam = toCpuU8Mask2D(sam_masked);
                const core::Tensor pnt = toCpuU8Mask2D(paint_masked);
                size_t area = 0, c_rim = 0, c_paint = 0, c_sam = 0;
                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x) {
                        if (circ.is_valid() && !sampleMaskNearest(circ, x, y, w, h))
                            continue;
                        ++area;
                        if (occ.is_valid() && sampleMaskNearest(occ, x, y, w, h)) {
                            ++c_rim;
                        } else if (pnt.is_valid() && sampleMaskNearest(pnt, x, y, w, h)) {
                            ++c_paint;
                        } else if (sam.is_valid() && sampleMaskNearest(sam, x, y, w, h)) {
                            ++c_sam;
                        }
                    }
                }
                const double denom = area > 0 ? double(area) : 1.0;
                nb::dict d;
                d["rim"] = double(c_rim) / denom;
                d["paint"] = double(c_paint) / denom;
                d["sam"] = double(c_sam) / denom;
                d["masked"] = double(c_rim + c_paint + c_sam) / denom;
                return d;
            },
            nb::arg("h"), nb::arg("w"),
            nb::arg("circle_valid") = std::nullopt,
            nb::arg("occluder_masked") = std::nullopt,
            nb::arg("sam_masked") = std::nullopt,
            nb::arg("paint_masked") = std::nullopt,
            "Compute per-layer masked fraction inside the valid lens area.");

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
               const std::optional<std::tuple<float, float, float, std::string>>& cursor) {
                core::Tensor frame = frame_rgb.tensor();
                if (frame.device() != core::Device::CPU)
                    frame = frame.cpu();
                if (frame.dtype() != core::DataType::UInt8)
                    frame = frame.to(core::DataType::UInt8);
                frame = frame.contiguous();
                const int h = static_cast<int>(frame.shape()[0]);
                const int w = static_cast<int>(frame.shape()[1]);
                const core::Tensor circ = toCpuU8Mask2D(circle_valid);
                const core::Tensor occ = toCpuU8Mask2D(occluder_masked);
                const core::Tensor sam = toCpuU8Mask2D(sam_masked);
                const core::Tensor pnt = toCpuU8Mask2D(paint_masked);
                const core::Tensor st = toCpuU8Mask2D(static_masked);

                auto out = core::Tensor::empty({size_t(h), size_t(w * 2), size_t(3)}, core::Device::CPU, core::DataType::UInt8);
                const uint8_t* fptr = frame.ptr<uint8_t>();
                uint8_t* optr = out.ptr<uint8_t>();
                const int out_w = w * 2;
                const float a = std::clamp(alpha, 0.0f, 1.0f);

                std::vector<uint8_t> occ_grid(size_t(h) * w, 0);
                std::vector<uint8_t> usr_grid(size_t(h) * w, 0);
                std::vector<uint8_t> st_grid(size_t(h) * w, 0);
                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x) {
                        const size_t idx = static_cast<size_t>(y) * w + x;
                        const bool in_c = !circ.is_valid() || sampleMaskNearest(circ, x, y, w, h);
                        const bool is_occ = occ.is_valid() && sampleMaskNearest(occ, x, y, w, h);
                        const bool is_sam = sam.is_valid() && sampleMaskNearest(sam, x, y, w, h);
                        const bool is_pnt = pnt.is_valid() && sampleMaskNearest(pnt, x, y, w, h);
                        const bool is_st = st.is_valid() && sampleMaskNearest(st, x, y, w, h);
                        occ_grid[idx] = (is_occ && in_c) ? 1 : 0;
                        usr_grid[idx] = ((is_sam || is_pnt) && in_c) ? 1 : 0;
                        st_grid[idx] = (is_st && in_c) ? 1 : 0;

                        const float r = fptr[idx * 3 + 0];
                        const float g = fptr[idx * 3 + 1];
                        const float b = fptr[idx * 3 + 2];
                        float lr = r, lg = g, lb = b;
                        const bool hatch = ((x + y) % 7) < 2;
                        if (show_overlay) {
                            if (!in_c) {
                                lr = r * 0.18f + 10.0f * 0.82f;
                                lg = g * 0.18f + 12.0f * 0.82f;
                                lb = b * 0.18f + 18.0f * 0.82f;
                            } else {
                                if (is_occ) {
                                    lr = lr * (1.0f - a) + warning_rgb[0] * a;
                                    lg = lg * (1.0f - a) + warning_rgb[1] * a;
                                    lb = lb * (1.0f - a) + warning_rgb[2] * a;
                                    if (hatch) {
                                        lr = 0.5f * (lr + warning_rgb[0]);
                                        lg = 0.5f * (lg + warning_rgb[1]);
                                        lb = 0.5f * (lb + warning_rgb[2]);
                                    }
                                }
                                if (is_sam || is_pnt) {
                                    lr = lr * (1.0f - a) + error_rgb[0] * a;
                                    lg = lg * (1.0f - a) + error_rgb[1] * a;
                                    lb = lb * (1.0f - a) + error_rgb[2] * a;
                                }
                            }
                        }
                        const size_t l_off = (static_cast<size_t>(y) * out_w + x) * 3;
                        optr[l_off + 0] = static_cast<uint8_t>(std::clamp(std::lround(lr), 0L, 255L));
                        optr[l_off + 1] = static_cast<uint8_t>(std::clamp(std::lround(lg), 0L, 255L));
                        optr[l_off + 2] = static_cast<uint8_t>(std::clamp(std::lround(lb), 0L, 255L));

                        const bool keep = in_c && !is_occ && !is_sam && !is_pnt;
                        const size_t r_off = (static_cast<size_t>(y) * out_w + (x + w)) * 3;
                        if (keep) {
                            optr[r_off + 0] = fptr[idx * 3 + 0];
                            optr[r_off + 1] = fptr[idx * 3 + 1];
                            optr[r_off + 2] = fptr[idx * 3 + 2];
                        } else if (in_c && hatch) {
                            optr[r_off + 0] = 46;
                            optr[r_off + 1] = 50;
                            optr[r_off + 2] = 60;
                        } else {
                            optr[r_off + 0] = 20;
                            optr[r_off + 1] = 22;
                            optr[r_off + 2] = 26;
                        }
                    }
                }

                // Draw contours on left half
                if (show_overlay) {
                    for (int y = 1; y < h; ++y) {
                        for (int x = 1; x < w; ++x) {
                            const size_t idx = static_cast<size_t>(y) * w + x;
                            const size_t l_off = (static_cast<size_t>(y) * out_w + x) * 3;
                            if (occ_grid[idx] && (occ_grid[idx] != occ_grid[idx - 1] || occ_grid[idx] != occ_grid[idx - w])) {
                                optr[l_off + 0] = static_cast<uint8_t>(std::clamp(std::lround(warning_rgb[0]), 0L, 255L));
                                optr[l_off + 1] = static_cast<uint8_t>(std::clamp(std::lround(warning_rgb[1]), 0L, 255L));
                                optr[l_off + 2] = static_cast<uint8_t>(std::clamp(std::lround(warning_rgb[2]), 0L, 255L));
                            }
                            if (usr_grid[idx] && (usr_grid[idx] != usr_grid[idx - 1] || usr_grid[idx] != usr_grid[idx - w])) {
                                optr[l_off + 0] = static_cast<uint8_t>(std::clamp(std::lround(error_rgb[0] * 1.25f), 0L, 255L));
                                optr[l_off + 1] = static_cast<uint8_t>(std::clamp(std::lround(error_rgb[1] * 1.25f), 0L, 255L));
                                optr[l_off + 2] = static_cast<uint8_t>(std::clamp(std::lround(error_rgb[2] * 1.25f), 0L, 255L));
                            }
                            if (st_grid[idx] && (st_grid[idx] != st_grid[idx - 1] || st_grid[idx] != st_grid[idx - w]) && (((x + y) / 3) % 2 == 0)) {
                                optr[l_off + 0] = 255;
                                optr[l_off + 1] = 214;
                                optr[l_off + 2] = 208;
                            }
                        }
                    }
                }

                // Optional SAM box
                if (show_overlay && box.has_value()) {
                    const auto [bx0, by0, bx1, by1] = *box;
                    const int x0 = std::clamp(int(std::lround(std::min(bx0, bx1) * w)), 0, w - 1);
                    const int x1 = std::clamp(int(std::lround(std::max(bx0, bx1) * w)), 0, w - 1);
                    const int y0 = std::clamp(int(std::lround(std::min(by0, by1) * h)), 0, h - 1);
                    const int y1 = std::clamp(int(std::lround(std::max(by0, by1) * h)), 0, h - 1);
                    auto put = [&](int x, int y) {
                        const size_t off = (static_cast<size_t>(y) * out_w + x) * 3;
                        optr[off + 0] = 94;
                        optr[off + 1] = 210;
                        optr[off + 2] = 255;
                    };
                    for (int x = x0; x <= x1; ++x) {
                        put(x, y0);
                        put(x, y1);
                    }
                    for (int y = y0; y <= y1; ++y) {
                        put(x0, y);
                        put(x1, y);
                    }
                }

                // SAM seed points
                for (const auto& [px, py, positive] : points) {
                    const int cx = int(px * w);
                    const int cy = int(py * h);
                    for (int dy = -6; dy <= 6; ++dy) {
                        const int y = cy + dy;
                        if (y < 0 || y >= h)
                            continue;
                        for (int dx = -6; dx <= 6; ++dx) {
                            const int x = cx + dx;
                            if (x < 0 || x >= w)
                                continue;
                            const int d2 = dx * dx + dy * dy;
                            if (d2 > 42)
                                continue;
                            const size_t off = (static_cast<size_t>(y) * out_w + x) * 3;
                            if (d2 <= 30) {
                                optr[off + 0] = positive ? 64 : 235;
                                optr[off + 1] = positive ? 209 : 82;
                                optr[off + 2] = positive ? 82 : 72;
                            } else {
                                optr[off + 0] = 255;
                                optr[off + 1] = 255;
                                optr[off + 2] = 255;
                            }
                        }
                    }
                }

                // Brush cursor ring on both halves
                if (cursor.has_value()) {
                    const auto& [cu, cv, r, mode] = *cursor;
                    const bool dashed = (mode == "erase");
                    const int ri = int(std::ceil(r + 3.0f));
                    for (int off_x : {0, w}) {
                        const float cx = cu * w + float(off_x);
                        const float cy = cv * h;
                        const int y0 = std::max(0, int(cy) - ri);
                        const int y1 = std::min(h - 1, int(cy) + ri);
                        const int x0 = std::max(0, int(cx) - ri);
                        const int x1 = std::min(out_w - 1, int(cx) + ri);
                        for (int y = y0; y <= y1; ++y) {
                            for (int x = x0; x <= x1; ++x) {
                                const float d = std::hypot(float(x) - cx, float(y) - cy);
                                if (d <= 1.2f) {
                                    const size_t off = (static_cast<size_t>(y) * out_w + x) * 3;
                                    optr[off + 0] = optr[off + 1] = optr[off + 2] = 255;
                                    continue;
                                }
                                const bool inner = std::abs(d - r) <= 0.9f;
                                const bool outer = !inner && std::abs(d - (r + 1.4f)) <= 0.7f;
                                if (!inner && !outer)
                                    continue;
                                if (dashed) {
                                    const float ang = std::atan2(float(y) - cy, float(x) - cx) + 3.14159265f;
                                    if (static_cast<int>(ang / 0.314159265f) % 2 != 0)
                                        continue;
                                }
                                const size_t off = (static_cast<size_t>(y) * out_w + x) * 3;
                                if (inner) {
                                    optr[off + 0] = optr[off + 1] = optr[off + 2] = 255;
                                } else {
                                    optr[off + 0] = static_cast<uint8_t>(optr[off + 0] * 0.3f);
                                    optr[off + 1] = static_cast<uint8_t>(optr[off + 1] * 0.3f);
                                    optr[off + 2] = static_cast<uint8_t>(optr[off + 2] * 0.3f);
                                }
                            }
                        }
                    }
                }
                return PyTensor(std::move(out));
            },
            nb::arg("frame_rgb"),
            nb::arg("circle_valid") = std::nullopt,
            nb::arg("occluder_masked") = std::nullopt,
            nb::arg("sam_masked") = std::nullopt,
            nb::arg("paint_masked") = std::nullopt,
            nb::arg("static_masked") = std::nullopt,
            nb::arg("alpha") = 0.55f,
            nb::arg("error_rgb") = std::array<float, 3>{235.0f, 82.0f, 72.0f},
            nb::arg("warning_rgb") = std::array<float, 3>{240.0f, 178.0f, 64.0f},
            nb::arg("show_overlay") = true,
            nb::arg("points") = std::vector<std::tuple<float, float, bool>>{},
            nb::arg("box") = std::nullopt,
            nb::arg("cursor") = std::nullopt,
            "Compose side-by-side [Frame + mask | Training view] uint8 RGB monitor tensor.");

        m.def(
            "render_filmstrip_lane",
            [](const std::vector<std::optional<PyTensor>>& tiles,
               const int w, const int h,
               const bool is_fisheye,
               const std::array<int, 3>& bg_rgb,
               const std::vector<uint8_t>& dim_cols,
               const float dim_amount) {
                auto out = core::Tensor::empty({size_t(h), size_t(w), size_t(4)}, core::Device::CPU, core::DataType::UInt8);
                uint8_t* dst = out.ptr<uint8_t>();
                const uint8_t br = static_cast<uint8_t>(std::clamp(bg_rgb[0], 0, 255));
                const uint8_t bg = static_cast<uint8_t>(std::clamp(bg_rgb[1], 0, 255));
                const uint8_t bb = static_cast<uint8_t>(std::clamp(bg_rgb[2], 0, 255));
                for (size_t i = 0; i < size_t(w) * h; ++i) {
                    dst[4 * i + 0] = br;
                    dst[4 * i + 1] = bg;
                    dst[4 * i + 2] = bb;
                    dst[4 * i + 3] = 255;
                }
                const size_t n = tiles.size();
                if (n > 0 && w >= 4 && h >= 4) {
                    const double tw = double(w) / double(n);
                    const int side_h = std::max(4, h - 2);
                    const int y0 = (h - side_h) / 2;
                    for (size_t k = 0; k < n; ++k) {
                        if (!tiles[k] || !tiles[k]->tensor().is_valid())
                            continue;
                        core::Tensor f = tiles[k]->tensor();
                        if (f.device() != core::Device::CPU)
                            f = f.cpu();
                        if (f.dtype() != core::DataType::UInt8)
                            f = f.to(core::DataType::UInt8);
                        f = f.contiguous();
                        if (f.ndim() != 3 || f.shape()[2] < 3)
                            continue;
                        const int fh = static_cast<int>(f.shape()[0]);
                        const int fw = static_cast<int>(f.shape()[1]);
                        const int fc = static_cast<int>(f.shape()[2]);
                        const int c0y = is_fisheye ? int(fh * 0.12) : 0;
                        const int c1y = is_fisheye ? int(fh * 0.88) : fh;
                        const int c0x = is_fisheye ? int(fw * 0.12) : 0;
                        const int c1x = is_fisheye ? int(fw * 0.88) : fw;
                        const int side_w = is_fisheye ? std::min(side_h, std::max(4, int(tw - 2.0)))
                                                      : std::max(4, std::min(int(tw - 2.0), int(side_h * 1.6)));
                        const int x0 = std::clamp(int(std::lround(double(k) * tw + (tw - side_w) * 0.5)), 0, std::max(0, w - side_w));
                        const uint8_t* fp = f.ptr<uint8_t>();
                        for (int dy = 0; dy < side_h; ++dy) {
                            const int sy = std::clamp(c0y + (dy * (c1y - c0y)) / side_h, 0, fh - 1);
                            for (int dx = 0; dx < side_w; ++dx) {
                                const int sx = std::clamp(c0x + (dx * (c1x - c0x)) / side_w, 0, fw - 1);
                                const size_t soff = (static_cast<size_t>(sy) * fw + sx) * fc;
                                const size_t doff = (static_cast<size_t>(y0 + dy) * w + (x0 + dx)) * 4;
                                dst[doff + 0] = fp[soff + 0];
                                dst[doff + 1] = fp[soff + 1];
                                dst[doff + 2] = fp[soff + 2];
                            }
                        }
                    }
                }
                if (dim_cols.size() == size_t(w) && dim_amount > 0.0f) {
                    const float keep = 1.0f - std::clamp(dim_amount, 0.0f, 1.0f);
                    const float amt = 1.0f - keep;
                    for (int x = 0; x < w; ++x) {
                        if (!dim_cols[x])
                            continue;
                        for (int y = 0; y < h; ++y) {
                            const size_t off = (static_cast<size_t>(y) * w + x) * 4;
                            dst[off + 0] = static_cast<uint8_t>(dst[off + 0] * keep + br * amt);
                            dst[off + 1] = static_cast<uint8_t>(dst[off + 1] * keep + bg * amt);
                            dst[off + 2] = static_cast<uint8_t>(dst[off + 2] * keep + bb * amt);
                        }
                    }
                }
                return PyTensor(std::move(out));
            },
            nb::arg("tiles"), nb::arg("w"), nb::arg("h"),
            nb::arg("is_fisheye"), nb::arg("bg_rgb"),
            nb::arg("dim_cols") = std::vector<uint8_t>{}, nb::arg("dim_amount") = 0.68f,
            "Render a filmstrip timeline lane RGBA uint8 tensor from preview frame tensors.");
    }

} // namespace lfs::python
