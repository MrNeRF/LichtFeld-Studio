# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Frame extraction using Capture's source, clip selection and transport."""

from array import array
from bisect import bisect_left, bisect_right
from _lfs_path_io import Path
import math
from threading import Lock
from uuid import uuid4

import lichtfeld as lf

from .extraction_batch import ExtractionBatch, ExtractionResult, selection_snapshot
from .extraction_settings import DEFAULTS, apply_sequence_sampling, next_output, queued_source_info, validated, validated_format


OUTPUT = 6  # Stage IDs 3–5 belong to masks, tracking and dataset export.


def kept_frame_intervals(times, selection, spans, first, stop):
    """Resolve Capture spans to half-open frame index intervals."""
    for span in spans:
        begin = bisect_left(times, span.start - 1e-6, first, stop)
        end = bisect_right(times, span.end + 1e-6, begin, stop)
        # Exclusions own their endpoints, while in/out handles include theirs.
        if begin < end and not selection.is_time_kept(times[begin]):
            begin += 1
        if begin < end and not selection.is_time_kept(times[end - 1]):
            end -= 1
        if begin < end:
            yield begin, end


def clip_segments(clip, times, selection, spans, interval, follow_end=False):
    """Snap inclusive Capture spans to clip-local decoder timestamps."""
    first = clip["start_frame"]
    stop = first + clip["frame_count"]
    offset = clip["start_time"]
    result = []
    for begin, end in kept_frame_intervals(times, selection, spans, first, stop):
        start = max(0.0, times[begin] - offset)
        until = times[end] - offset if end < stop else clip["duration"]
        sample_time = start if interval and end == begin + 1 else -1.0
        if interval:
            # Interval mode includes its end. Midpoints also avoid losing a
            # frame to roundoff when subtracting the clip origin.
            if begin > first:
                start = (times[begin - 1] + times[begin]) / 2 - offset
            if end < stop:
                until = (times[end - 1] + times[end]) / 2 - offset
            elif follow_end:
                until = -1.0
        result.append((start, until, sample_time))
    return result


def register_extraction_capability():
    from ..capabilities import CapabilityRegistry, CapabilitySchema
    CapabilityRegistry.instance().register(
        "capture.frame_extraction", _extraction_request,
        "Run the configured Frame Extractor Output batch. Use action=start, status or cancel. "
        "Pass the returned job_id to cancel or to check a specific run. Only the latest run is available.",
        CapabilitySchema(properties={"action": {"type": "string", "enum": ["start", "status", "cancel"]},
                                     "job_id": {"type": "string"}}, required=["action"]),
        plugin_name="capture", requires_gui=False)


def _extraction_request(args, _context):
    from .controller import get_existing_extractor

    action = args.get("action")
    if action not in ("start", "status", "cancel") or args.keys() - {"action", "job_id"}:
        return {"success": False, "error": "Expected action=start, status or cancel and optional job_id"}
    studio = get_existing_extractor()
    if studio is None:
        return {"success": False, "error": "Open Frame Extractor first"}
    runner = studio.extraction
    if action == "start":
        if "job_id" in args or runner.future is not None:
            return {"success": False, "error": "Start requires an idle workspace and no job_id"}
        runner.start(studio, batch=True)
        if runner.future is None:
            return {"success": False, "error": studio.error or "Configure the Frame Extractor Output stage first"}
    elif ("job_id" in args or action == "cancel") and (not runner.job_id or args.get("job_id") != runner.job_id):
        return {"success": False, "error": "Unknown frame extraction job_id"}
    if action == "cancel":
        runner.cancel()
    if runner.future is not None:
        return {"job_id": runner.job_id, "state": "cancelling" if runner.control.cancelled else "running",
                "progress": runner.progress_fraction()}
    return {"job_id": runner.job_id, **runner.last_run}


class Extraction:
    def __init__(self):
        self.enabled = False
        self.options = {}
        self.results = {}
        self.job_id = None
        self.last_run = {"state": "idle"}
        self.proposals = {}
        self.keep_going = True
        self.output_root = ""
        self.queued = []
        self.selected_queue_path = ""
        self.target_path = ""
        self.explicit_outputs = set()
        self.advanced = False
        self.retry_paths = set()
        self.running_batch_paths = set()
        self.queue_info = {}
        self.pending_queue_settings = {}
        self.queue_errors = {}
        self.queue_probes = {}
        self.control = None
        self.open_cancellation = None
        self.future = None
        self._progress_lock = Lock()
        self.completed = 0
        self.current = self._displayed = ""
        self.total = 0
        self.pre_mask = True

    def supports_pre_mask(self, s):
        return (self.enabled and s.source is not None and 1 <= s.lens_count <= 2
                and s.source_kind in ("video", "lidar_rig_mcap", "tersus_mcap", "image_folder"))

    def people_masks_only(self, s):
        return self.enabled and self.ordinary(s)

    def clip_has_people_mask(self, s, index):
        return self.exports_masks(s) and self.has_reviewed_people_mask(s, index)

    def has_reviewed_people_mask(self, s, index):
        if not self.people_masks_only(s) or not s._sam_enabled_in_clip(index):
            return False
        first, stop = s._clip_span(index)
        return ((index, 0) in s.mask_range_jobs
                or any(lens == 0 and first <= frame < stop for lens, frame in s.sam_single))

    def exports_masks(self, s):
        return self.pre_mask and self.supports_pre_mask(s)

    def set_pre_mask(self, s, enabled):
        if self.future or not self.supports_pre_mask(s):
            return
        enabled = bool(enabled)
        if self.pre_mask == enabled:
            return
        self.pre_mask = enabled
        for path in self.clip_paths(s):
            self.results.pop(path, None)
        s.touch()

    @staticmethod
    def ordinary(s):
        return s.source_kind == "video" and s.lens_count == 1 and bool(s.clips)

    def target_index(self, s):
        if s.stage in (2, 3):
            return s.active_clip_index()
        return next((index for index, clip in enumerate(s.clips)
                     if self.target_path and clip["path"] == self.target_path), s.active_clip_index())

    def select_clip(self, s, index):
        if self.future or not 0 <= index < len(s.clips):
            return False
        path = s.clips[index]["path"]
        if path != self.target_path:
            self.target_path = path
        self.select_queued(s, "")
        s.touch()
        return True

    def settings(self, s, index=None):
        path = (s.clips[self.target_index(s) if index is None else index]["path"]
                if s.source_kind == "video" and s.clips else s.capture_path)
        return self.settings_for_path(path) if path else DEFAULTS

    def output_settings(self, s):
        if not self.enabled:
            return DEFAULTS
        if s.stage == OUTPUT and self.selected_queue_path:
            return self.settings_for_path(self.selected_queue_path)
        return self.settings(s)

    def queued_video_info(self):
        return self.queue_info.get(self.selected_queue_path)

    def select_queued(self, s, path):
        if self.future or (path and path not in self.queued):
            return
        if self.selected_queue_path != path:
            s.error = ""
        self.selected_queue_path = path
        if path and path not in self.queue_info and path not in self.queue_probes:
            self._probe_queued(s, path)
        s.touch()

    def _probe_queued(self, s, path):
        self.queue_errors.pop(path, None)
        cancellation = lf.capture.OpenCancellation()

        def probe():
            source = lf.capture.open(path, cancellation=cancellation)
            return queued_source_info(source)

        future = s.pool.submit(probe)
        probe_job = (future, cancellation)
        self.queue_probes[path] = probe_job

        def finish():
            if self.queue_probes.get(path) is not probe_job:
                return
            del self.queue_probes[path]
            try:
                self.queue_info[path] = future.result()
                pending = self.pending_queue_settings.pop(path, None)
                if pending is not None:
                    donor_kind, sampling = pending
                    if self.queue_info[path][0] == donor_kind:
                        options = self.settings_for_path(path)
                        for key, value in sampling.items():
                            self.change(options, key, value)
            except Exception as exc:
                error = lf.ui.tr("capture.err_open_failed").format(error=exc)
                self.queue_errors[path] = error
                if self.selected_queue_path == path:
                    s.error = error
            s.touch()

        future.add_done_callback(lambda _: s.post(finish))

    def clip_paths(self, s):
        return [clip["path"] for clip in s.clips] if s.source_kind == "video" and s.clips else [s.capture_path]

    def apply_to_all(self, s):
        if self.future or s.stage not in (2, OUTPUT):
            return
        donor = self.output_settings(s) if s.stage == OUTPUT else self.settings(s)
        common = ("format", "quality")
        ordinary_keys = ("mode", "fps", "interval", "sharp", "algorithm", "strategy",
                         "threshold", "candidates")
        composite_keys = ("sequence_mode", "fps", "interval")
        active = self.clip_paths(s)

        def source_kind(path):
            if path in active:
                return self.ordinary(s)
            info = self.queue_info.get(path)
            return info[0] if info is not None else None

        donor_kind = source_kind(donor.get("video"))
        if donor_kind is None:
            return
        for path in dict.fromkeys(active + self.queued):
            if not path or path == donor.get("video"):
                continue
            opts = self.settings_for_path(path)
            for key in common:
                self.change(opts, key, donor[key])
            keys = ordinary_keys if donor_kind else composite_keys
            target_kind = source_kind(path)
            if target_kind == donor_kind:
                for key in keys:
                    self.change(opts, key, donor[key])
            elif target_kind is None and path in self.queued:
                self.pending_queue_settings[path] = (donor_kind, {key: donor[key] for key in keys})
                if path not in self.queue_probes:
                    self._probe_queued(s, path)
        s.touch()

    def settings_for_path(self, path):
        if path not in self.options:
            video = Path(path)
            root = Path(self.output_root) if self.output_root else video.parent
            reserved = {Path(opts["output"]) for opts in self.options.values()}
            folder = next_output(root / (video.stem + "_frames"), reserved)
            self.options[path] = dict(DEFAULTS, video=path, output=str(folder))
        return self.options[path]

    def set_destination(self, options, output):
        self.explicit_outputs.add(options["video"])
        self.change(options, "output", output)

    def set_output_root(self, s, root):
        if self.future or not root:
            return
        path = Path(root)
        if not path.is_absolute():
            return
        self.output_root = str(path)
        keys = self.clip_paths(s)
        reserved = {Path(self.options[key]["output"]) for key in self.explicit_outputs}
        for key in dict.fromkeys(keys + self.queued):
            if key and key not in self.explicit_outputs:
                folder = next_output(path / (Path(key).stem + "_frames"), reserved)
                self.change(self.settings_for_path(key), "output", str(folder))
        s.touch()

    def queue_videos(self, s, paths):
        if self.future:
            return
        known = {Path(path) for path in s.video_paths or [s.capture_path]}
        known.update(map(Path, self.queued))
        for path in paths:
            candidate = Path(path)
            if candidate.is_absolute() and candidate not in known:
                known.add(candidate)
                self.queued.append(path)
                self.settings_for_path(path)
        s.touch()

    def _cancel_queue_probe(self, path):
        self.pending_queue_settings.pop(path, None)
        job = self.queue_probes.pop(path, None)
        if job is not None:
            future, cancellation = job
            cancellation.cancel()
            future.cancel()

    def remove_queued(self, s, path):
        if self.future or path not in self.queued:
            return
        self.queued.remove(path)
        owner = self.results.get(path)
        if path in self.retry_paths or (owner and (owner.error or owner.stopped)):
            for alias in self.queued:
                result = self.results.get(alias)
                if result and result.included_in == path:
                    self.retry_paths.add(alias)
                    self.results.pop(alias)
        self.retry_paths.discard(path)
        self.queue_info.pop(path, None)
        self.queue_errors.pop(path, None)
        self._cancel_queue_probe(path)
        if self.selected_queue_path == path:
            self.selected_queue_path = ""
        self.results.pop(path, None)
        if path not in s.video_paths and path != s.capture_path:
            self.options.pop(path, None)
            self.explicit_outputs.discard(path)
        self.proposals.clear()
        s.touch()

    def change(self, options, key, value):
        if "video" not in options:
            return
        if self.future or options[key] == value:
            return
        pending = self.pending_queue_settings.get(options["video"])
        if pending is not None and key in pending[1]:
            self.pending_queue_settings.pop(options["video"])
        if key == "output":
            self.proposals.clear()
        self.results.pop(options["video"], None)
        options[key] = value

    def color_changed(self, s, clip_index):
        if not self.enabled:
            return
        paths = self.clip_paths(s)
        if self.ordinary(s) and clip_index is not None:
            paths = [s.clips[clip_index]["path"]]
        for path in paths:
            self.results.pop(path, None)
        for key, result in tuple(self.results.items()):
            if result.included_in in paths:
                del self.results[key]

    def segments(self, s, index, spans=None, selection=None):
        if s.clip_is_excluded(index):
            return []
        opts = self.settings(s, index)
        if selection is None:
            selection = s.capture_range
        if spans is None:
            spans = selection.kept_segments(s.duration)
        follow = not (opts["sharp"] and opts["strategy"] == "window")
        return clip_segments(s.clips[index], s.frame_times, selection, spans, opts["mode"] == "interval", follow)

    @staticmethod
    def _composite_clip_range(s, index):
        if s.clip_is_excluded(index):
            return None
        span = s._clip_span(index)
        kept = s.clip_kept_frames(span) if span is not None else None
        if kept is None:
            return None
        selection = s._copy_capture_range(timing_only=True)
        first, stop = kept
        # The controller span is half-open, but CaptureRange includes both endpoints.
        selection.in_time = s.frame_times[first]
        selection.out_time = s.frame_times[stop - 1]
        return selection

    def range_changed(self, s):
        if not self.results:
            return
        if not self.ordinary(s):
            for index, path in enumerate(self.clip_paths(s)):
                result = self.results.get(path)
                if not result or result.range_revision == s.range_rev:
                    continue
                if result.selected_frames is not None and s.source is not None:
                    selection = (self._composite_clip_range(s, index)
                                 if s.source_kind == "video" and len(s.clips) > 1
                                 else s._copy_capture_range(timing_only=True))
                    if selection is not None:
                        opts = self.settings_for_path(path)
                        try:
                            apply_sequence_sampling(selection, opts, {"fps": "fps", "interval": "interval"})
                        except ValueError:
                            del self.results[path]
                            continue
                        frames = array("Q", selection_snapshot(s.source, selection)).tobytes()
                        if frames == result.selected_frames:
                            self.results[path] = result._replace(range_revision=s.range_rev)
                            continue
                del self.results[path]
            return
        spans = s.capture_range.kept_segments(s.duration)
        for index, clip in enumerate(s.clips):
            result = self.results.get(clip["path"])
            if result and result.segments != self.segments(s, index, spans):
                del self.results[clip["path"]]

    def estimate(self, s):
        if not self.enabled or not self.ordinary(s) or s.stage != 2:
            return ""
        opts = self.settings(s)
        clip = s.clips[self.target_index(s)]
        spans = s.capture_range.kept_segments(s.duration)
        segments = clip_segments(clip, s.frame_times, s.capture_range, spans, False)
        try:
            if opts["mode"] == "fps":
                fps = min(float(opts["fps"]), clip["fps"])
                if not math.isfinite(fps) or fps <= 0:
                    return ""
                count = sum(lf.capture._fps_sample_count(a, b, fps) for a, b, _ in segments)
            else:
                step = int(opts["interval"])
                if step <= 0:
                    return ""
                count = sum(math.ceil((b - a) * clip["fps"] / step - 1e-6) for a, b, _ in segments)
        except (ValueError, OverflowError):
            return ""
        return lf.ui.tr("video_extractor.estimated_frames").format(count)

    def retain(self, paths, *, close_session=False):
        # A review owns the frame descriptors. Release them when their clip leaves.
        self.proposals.clear()
        active_paths = {Path(path) for path in paths}
        for path in tuple(self.queued):
            if close_session or Path(path) in active_paths:
                self.queued.remove(path)
                self.queue_info.pop(path, None)
                self.queue_errors.pop(path, None)
                self._cancel_queue_probe(path)
                if self.selected_queue_path == path:
                    self.selected_queue_path = ""
        keep = set(paths) | set(self.queued)
        self.explicit_outputs.intersection_update(keep)
        self.retry_paths.intersection_update(keep)
        if self.target_path not in paths:
            self.target_path = ""
        for entries in (self.options, self.results):
            for key in entries.keys() - keep:
                del entries[key]

    def accept_outputs(self, s):
        if self.future or not self.enabled or s.stage != OUTPUT:
            return
        for key, output in tuple(self.proposals.items()):
            self.change(self.options[key], "output", output)
        s.touch()

    def cancel(self):
        if self.control is not None and self.future is not None and not self.future.done():
            self.control.cancel()
            if self.open_cancellation is not None:
                self.open_cancellation.cancel()

    @staticmethod
    def _current_paths(s):
        paths = {Path(path) for path in s.video_paths}
        if s.capture_path:
            paths.add(Path(s.capture_path))
        return paths

    def _jobs(self, s, *, batch, retry):
        source = s.source
        selected_queue = self.selected_queue_path if not batch else ""
        paths = self.clip_paths(s)
        eligible = self.retry_paths if retry else None

        def includes(path):
            return eligible is None or path in eligible

        if not selected_queue and any(map(includes, paths)):
            target_index = self.target_index(s) if s.clips else 0
            selection = s._copy_capture_range(timing_only=True)
            if self.ordinary(s):
                spans = selection.kept_segments(s.duration)
                for i, path in enumerate(paths):
                    if not includes(path) or (not batch and i != target_index):
                        continue
                    segments = self.segments(s, i, spans, selection)
                    if segments:
                        yield self.settings(s, i), segments, selection, None, i
            elif s.source_kind == "video" and len(s.clips) > 1:
                for i, path in enumerate(paths):
                    if not includes(path) or (not batch and i != target_index):
                        continue
                    selection = self._composite_clip_range(s, i)
                    frames = source.select_frames(selection) if selection is not None else []
                    if frames:
                        yield self.settings(s, i), None, selection, frames, i
            else:
                frames = selection_snapshot(source, selection)
                if frames:
                    yield self.settings(s), None, selection, frames, None

        current_paths = self._current_paths(s)
        for path in self.queued:
            if includes(path) and Path(path) not in current_paths and (batch or path == selected_queue):
                yield self.settings_for_path(path), None, None, None, None

    def can_retry(self, s):
        return bool(self.retry_paths and s.stage == OUTPUT and s.source is not None and
                    next(self._jobs(s, batch=True, retry=True), None) is not None)

    def start(self, s, batch=False, retry=False):
        if not self.enabled or s.stage != OUTPUT or s.source is None or s.source_change_blocked():
            return
        batch = batch or retry
        if self.queue_probes:
            return

        self.proposals.clear()
        source = s.source
        composite_job = s.source_kind != "video" or (s.lens_count > 1 and len(s.clips) <= 1)
        current_paths = self._current_paths(s)
        range_revision = s.range_rev
        jobs = []
        composite_frames = {}
        try:
            for opts, segments, selection, frames, clip_index in self._jobs(s, batch=batch, retry=retry):
                opts = opts.copy()
                if segments:
                    # Use the known clip identity before handing off to the worker. Loading
                    # or changing an unrelated LUT cannot affect this extraction job.
                    clip = s.clips[clip_index]
                    panoramic = clip.get("assume_equirectangular") or (s.metadata or {}).get("equirectangular_tracking")
                    opts["color_transform"] = ("hdr_to_sdr" if panoramic else
                                               s.clip_input_color(clip_index) or s.input_color)
                jobs.append((opts, segments, selection, clip_index))
                if frames is not None:
                    composite_frames[opts["video"]] = array("Q", frames).tobytes()
            if not jobs:
                if retry:
                    s.touch()
                    return
                raise ValueError(lf.ui.tr("video_extractor.err_empty_selection"))
        except (ValueError, OSError) as exc:
            s.error = f'{lf.ui.tr("video_extractor.settings")} · {exc}'
            s.touch()
            return

        mask_spec = None
        clip_timelines = {}
        reviewed_clips = set()
        try:
            if self.ordinary(s):
                for _, segments, _, index in jobs:
                    if not segments or index is None or index in clip_timelines:
                        continue
                    clip = s.clips[index]
                    if self.clip_has_people_mask(s, index):
                        if clip.get("frame_times_unavailable"):
                            raise RuntimeError(lf.ui.tr("capture.err_video_timeline"))
                        reviewed_clips.add(index)
                    if index in reviewed_clips or clip.get("exact_video_times"):
                        first, stop = s._clip_span(index)
                        offset = float(clip["start_time"])
                        clip_timelines[index] = ([timestamp - offset for timestamp in s.frame_times[first:stop]], first)
            if reviewed_clips or (not self.people_masks_only(s) and self.exports_masks(s)):
                mask_spec = s.build_mask_spec()
                if (not reviewed_clips and mask_spec is not None
                        and not mask_spec.enable_lens_circle and not mask_spec.has_external_masks):
                    mask_spec = None
            if reviewed_clips and mask_spec is None:
                raise RuntimeError(lf.ui.tr("capture.mask_status_missing"))
        except (RuntimeError, ValueError, OSError) as exc:
            s.error = lf.ui.tr("capture.err_export_failed").format(error=exc)
            s.touch()
            return
        control = lf.capture.FrameExtractionControl()
        open_cancellation = lf.capture.OpenCancellation()
        keep_going = self.keep_going
        validation_labels = {key: lf.ui.tr(f"video_extractor.{key}") for key in (
            "settings", "masking_invalid_dilation", "masking_invalid_fov", "masking_invalid_seed",
            "masking_invalid_model", "quality_label")}
        occupied = lf.ui.tr("video_extractor.empty_destination")
        fields = {
            "quality": "quality_label", "fps": "fps_label", "interval": "interval_tooltip",
            "scale": "resolution", "width": "width", "height": "height", "rotation": "rotate_cw",
            "first": "first_source_frame_number", "candidates": "sharpness_coverage_label",
            "dilation": "masking_dilation", "seed": "masking_seed_frame", "threshold": "sharpness_threshold_label",
            "fov": "masking_fov", "view": "masking_view_fov", "x": "masking_seed_position",
            "y": "masking_seed_position",
        }
        validation_labels.update((key, lf.ui.tr(f"video_extractor.{label}")) for key, label in fields.items())
        empty_selection = lf.ui.tr("video_extractor.err_empty_selection")
        overlap = lf.ui.tr("video_extractor.destination_overlap")
        export_failure = lf.ui.tr("capture.err_export_failed")

        batch_job = ExtractionBatch(
            source, jobs, current_paths, composite_job, composite_frames,
            clip_timelines, reviewed_clips, mask_spec, range_revision, control,
            open_cancellation, keep_going, validation_labels, empty_selection,
            occupied, overlap, export_failure, self.pending_queue_settings.copy(),
            s.queued_source_color_arguments,
        )

        s._stop_timeline_transport()
        s.error = ""
        self.completed, self.total = 0, len(jobs)
        self.running_batch_paths = {opts["video"] for opts, *_ in jobs} if batch else set()
        if retry:
            # Temporarily excluded paths can become eligible again after a range edit.
            self.running_batch_paths.update(self.retry_paths)
        self.control = control
        self.open_cancellation = open_cancellation
        try:
            self.future = s.pool.submit(lambda: batch_job.run(self))
        except RuntimeError as exc:
            self.control = self.open_cancellation = None
            s.error = str(exc)
            s.touch()
            return
        self.job_id = uuid4().hex
        self.future.add_done_callback(lambda _: lf.ui.request_redraw())
        s.touch()

    def finish_clip_progress(self):
        with self._progress_lock:
            self.control.reset_progress()
            self.completed += 1

    def progress_fraction(self):
        with self._progress_lock:
            if self.control is None or not self.total:
                return 0.0
            return min(1.0, (self.completed + self.control.progress) / self.total)

    def percent(self):
        return f"{self.progress_fraction():.0%}"

    def poll(self, s):
        if not self.future:
            return False
        if not self.future.done():
            progress = self.progress_fraction()
            display = (self.current, round(100 * progress))
            if display != self._displayed:
                lf.capture._extraction_progress(progress)
                self._displayed = display
                return True
            return False
        try:
            results, proposals, resolved_settings = self.future.result()
            if s.source is None:
                self.last_run = {"state": "cancelled"}
                return True
            for path, (info, sampling) in resolved_settings.items():
                self.pending_queue_settings.pop(path, None)
                self.queue_errors.pop(path, None)
                self.queue_info[path] = info
                self.settings_for_path(path).update(sampling)
            if not self.control.cancelled:
                self.proposals = proposals
            if self.running_batch_paths:
                complete = {path for path, item in results.items() if not item.error and not item.stopped and not item.included_in}
                aliases = {path for path, item in results.items() if item.included_in}
                self.retry_paths = self.running_batch_paths - complete - aliases
            else:
                self.retry_paths.difference_update(path for path, item in results.items()
                                                   if not item.error and not item.stopped)
            for path, result in results.items():
                if result.stopped and not result.count:
                    self.results.pop(path, None)
                else:
                    if result.error.startswith("video_extractor.naming_error_"):
                        result = result._replace(error=lf.ui.tr(result.error))
                        results[path] = result
                    self.results[path] = result
            failures = [Path(path).name + " · " + r.error for path, r in results.items() if r.error]
            s.error = " · ".join(failures)
            if self.control.cancelled:
                s.error = lf.ui.tr("video_extractor.batch_stopped")
            # Snapshot only this run. UI results can include older clips and live review callbacks.
            state = "failed" if failures else "completed"
            if self.control.cancelled:
                state = "cancelled"
            elif proposals:
                state = "needs_destination"
            self.last_run = {
                "state": state,
                "results": {path: dict(count=r.count, warning=r.warning, error=r.error,
                                       stopped=r.stopped, included_in=r.included_in)
                            for path, r in results.items()},
                "proposals": dict(self.proposals),
            }
        except OSError as exc:
            s.error = lf.ui.tr("capture.err_export_failed").format(error=exc)
            self.last_run = {"state": "failed", "error": s.error}
        except Exception as exc:
            message = str(exc)
            localized = message.startswith("video_extractor.")
            s.error = lf.ui.tr(message) if localized else message
            self.last_run = {"state": "failed", "error": s.error}
        finally:
            self.future = self.control = self.open_cancellation = None
            self.running_batch_paths.clear()
            self.current = self._displayed = ""
            lf.capture._extraction_progress(-1.0)
        return True
