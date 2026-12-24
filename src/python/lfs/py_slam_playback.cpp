/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "py_slam_playback.hpp"
#include "py_tensor.hpp"
#include "py_video_color.hpp"
#include "python/python_runtime.hpp"
#include <array>
#include <core/path_utils.hpp>
#include <io/video/video_color.hpp>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <slam/recording_playback.hpp>

namespace lfs::python {
    void register_slam_playback(nanobind::module_& module) {
        namespace nb = nanobind;
        nb::class_<slam::RecordingPlaybackSnapshot>(module, "RecordingPlaybackSnapshot")
            .def_prop_ro("revision", [](const slam::RecordingPlaybackSnapshot& s) { return s.revision; })
            .def_prop_ro("running", [](const slam::RecordingPlaybackSnapshot& s) { return s.running; })
            .def_prop_ro("loading", [](const slam::RecordingPlaybackSnapshot& s) { return s.loading; })
            .def_prop_ro("paused", [](const slam::RecordingPlaybackSnapshot& s) { return s.paused; })
            .def_prop_ro("finished", [](const slam::RecordingPlaybackSnapshot& s) { return s.finished; })
            .def_prop_ro("lens_count", [](const slam::RecordingPlaybackSnapshot& s) { return s.lens_count; })
            .def_prop_ro("timestamp", [](const slam::RecordingPlaybackSnapshot& s) { return s.timestamp; })
            .def_prop_ro("duration", [](const slam::RecordingPlaybackSnapshot& s) { return s.duration; })
            .def_prop_ro("pair_skew_ns", [](const slam::RecordingPlaybackSnapshot& s) { return s.pair_skew_ns; })
            .def_prop_ro("error", [](const slam::RecordingPlaybackSnapshot& s) { return s.error; })
            .def_prop_ro("preview", [](const slam::RecordingPlaybackSnapshot& s) { nb::list out; for (size_t i = 0; i < s.lens_count; ++i) out.append(s.preview[i].is_valid() ? nb::cast(PyTensor(s.preview[i])) : nb::none()); return out; })
            .def_prop_ro("source_pts", [](const slam::RecordingPlaybackSnapshot& s) { return s.source_pts; })
            .def_prop_ro("stream_indices", [](const slam::RecordingPlaybackSnapshot& s) { return s.stream_indices; })
            .def_prop_ro("source_time_base_num", [](const slam::RecordingPlaybackSnapshot& s) { return s.source_time_base_num; })
            .def_prop_ro("source_time_base_den", [](const slam::RecordingPlaybackSnapshot& s) { return s.source_time_base_den; });
        nb::class_<slam::RecordingPlayback>(module, "RecordingPlayback")
            .def("__init__", [](slam::RecordingPlayback* self) {
                new (self) slam::RecordingPlayback([] { request_redraw(); });
            })
            .def("open", [](slam::RecordingPlayback& p, const std::string& path, const std::string& vendor, int width, bool allow_proxy, bool assume_equirectangular, bool exact_video_times, const std::optional<bool> convert_hdr_to_sdr, const std::string& color_transform, const ClipColorTransforms& clip_color_transforms) {
                    const auto color = resolvePythonVideoColorOptions(
                        convert_hdr_to_sdr, color_transform, io::video::VideoColorMode::HdrToSdr, clip_color_transforms);
                    nb::gil_scoped_release r;
                    p.open(core::utf8_to_path(path), slam::cameraVendorFromString(vendor), width, allow_proxy,
                           std::nullopt, assume_equirectangular, color, nullptr, exact_video_times); }, nb::arg("video"), nb::arg("vendor") = "auto", nb::arg("width") = 640, nb::arg("allow_proxy") = false, nb::arg("assume_equirectangular") = false, nb::kw_only(), nb::arg("exact_video_times") = false, nb::arg("convert_hdr_to_sdr") = nb::none(), nb::arg("color_transform") = "", nb::arg("clip_color_transforms") = ClipColorTransforms{})
            .def("_open_packed_fisheye", [](slam::RecordingPlayback& playback, const std::string& path, const int width, const std::string& layout, const bool reverse_lenses, const std::optional<bool> convert_hdr_to_sdr, const std::string& color_transform, const ClipColorTransforms& clip_color_transforms) {
                const auto packed = slam::packedFisheyeFromString(layout, reverse_lenses);
                const auto color = resolvePythonVideoColorOptions(
                    convert_hdr_to_sdr, color_transform, io::video::VideoColorMode::HdrToSdr, clip_color_transforms);
                nb::gil_scoped_release release;
                playback.open(core::utf8_to_path(path), slam::CameraVendor::Auto, width, true, packed, false, color); }, nb::arg("path"), nb::arg("width"), nb::arg("layout"), nb::arg("reverse_lenses"), nb::kw_only(), nb::arg("convert_hdr_to_sdr") = nb::none(), nb::arg("color_transform") = "", nb::arg("clip_color_transforms") = ClipColorTransforms{})
            .def("play", &slam::RecordingPlayback::play)
            .def("pause", &slam::RecordingPlayback::pause)
            .def("stop", &slam::RecordingPlayback::stop, nb::call_guard<nb::gil_scoped_release>())
            .def("seek", &slam::RecordingPlayback::seek, nb::arg("timestamp"), nb::arg("approximate") = false)
            .def("close", &slam::RecordingPlayback::close, nb::call_guard<nb::gil_scoped_release>())
            .def("has_pending_seek", &slam::RecordingPlayback::hasPendingSeek, nb::arg("displayed_revision"))
            .def("snapshot", [](const slam::RecordingPlayback& p) { return p.snapshot(); });
    }
} // namespace lfs::python
