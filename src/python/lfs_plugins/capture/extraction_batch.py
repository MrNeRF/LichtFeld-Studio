# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare, check and execute a snapshot of an extraction batch."""

from array import array
from dataclasses import dataclass
from typing import Callable, NamedTuple

from _lfs_path_io import Path
import lichtfeld as lf

from .extraction_settings import apply_sequence_sampling, next_output, queued_source_info, validated, validated_format


def selection_snapshot(source, selection):
    """Match exportFrames: videos share a timeline, rig cameras may differ."""
    if getattr(source, "kind", None) not in ("lidar_rig_mcap", "tersus_mcap"):
        return source.select_frames(selection)
    # Include lengths so changes across lens boundaries invalidate prior results.
    snapshot = array("Q")
    for lens in range(source.lens_count):
        indices = source.select_frames(selection, lens)
        snapshot.append(len(indices))
        snapshot.extend(indices)
    return snapshot if len(snapshot) > source.lens_count else ()


class ExtractionResult(NamedTuple):
    count: int
    warning: str
    review: object
    error: str
    segments: list | None
    stopped: bool = False
    included_in: str = ""
    range_revision: int | None = None
    selected_frames: bytes | None = None


@dataclass(frozen=True)
class ExtractionBatch:
    source: object
    jobs: list
    current_paths: set
    composite_job: bool
    composite_frames: dict
    clip_timelines: dict
    reviewed_clips: set
    mask_spec: object
    range_revision: int
    control: object
    open_cancellation: object
    keep_going: bool
    validation_labels: dict
    empty_selection: str
    occupied: str
    overlap: str
    export_failure: str
    pending_queue_settings: dict
    queued_source_color_arguments: Callable[[object], dict]

    def run(self, progress):
        results = {}
        resolved_settings = {}
        planned = self.prepare_jobs(progress, results, resolved_settings)
        if planned is None:
            return ({}, {}, {}) if self.control.cancelled else (results, {}, resolved_settings)
        checked, replacements = self.plan_destinations(planned, results)
        if checked is not None:
            self.execute_jobs(progress, checked, results)
        return results, replacements, resolved_settings

    def prepare_jobs(self, progress, results, resolved_settings):
        source = self.source
        jobs = self.jobs
        current_paths = self.current_paths
        composite_job = self.composite_job
        composite_frames = self.composite_frames
        clip_timelines = self.clip_timelines
        reviewed_clips = self.reviewed_clips
        mask_spec = self.mask_spec
        range_revision = self.range_revision
        control = self.control
        open_cancellation = self.open_cancellation
        keep_going = self.keep_going
        validation_labels = self.validation_labels
        empty_selection = self.empty_selection
        export_failure = self.export_failure
        planned = []
        processed = {Path(opts["video"]).resolve(): opts["video"]
                     for opts, _, rng, _ in jobs if rng is not None}
        if processed and composite_job:
            owner = next(iter(processed.values()))
            processed.update((path.resolve(), owner) for path in current_paths)
        for opts, segments, job_selection, clip_index in jobs:
            if control.cancelled:
                return None
            key = opts["video"]
            progress.current = Path(key).name
            lf.ui.request_redraw()
            try:
                job_source = source
                export_segments = segments
                timeline = clip_timelines.get(clip_index)
                input_path = key
                if job_selection is None:
                    target = Path(key).resolve()
                    owner = processed.get(target)
                    if owner is None:
                        # A later alias can reveal the identity even when this open fails.
                        processed[target] = key
                        job_source = lf.capture.open(key, cancellation=open_cancellation, index_variable_rate=True)
                        canonical = [Path(path).resolve() for path in job_source.video_paths]
                        owner = next((processed[path] for path in canonical
                                      if path != target and path in processed), None)
                        processed.update((path, owner or key) for path in (*canonical, target))
                    if owner is not None:
                        results[key] = ExtractionResult(0, "", None, "", None, included_in=owner)
                        continue
                    job_selection = lf.capture.CaptureRange()
                    job_selection.normalize(job_source.duration)
                    info = queued_source_info(job_source)
                    ordinary = info[0]
                    if not ordinary:
                        set_color = getattr(job_source, "set_color_options", None)
                        if callable(set_color):
                            set_color(**self.queued_source_color_arguments(job_source))
                    pending = self.pending_queue_settings.get(key)
                    sampling = pending[1] if pending is not None and pending[0] == ordinary else {}
                    resolved_settings[key] = info, sampling
                    if sampling:
                        opts = {**opts, **sampling}
                    if ordinary:
                        export_segments = [(0.0, -1.0, -1.0)]
                        if Path(key).is_dir():
                            input_path = str(canonical[0])
                        source_clips = job_source.clips()
                        clip = source_clips[0] if source_clips else {}
                        metadata = getattr(job_source, "metadata", None)
                        panoramic = clip.get("assume_equirectangular") or (
                            callable(metadata) and metadata().get("equirectangular_tracking"))
                        opts = {**opts, "color_transform": "hdr_to_sdr" if panoramic else "auto"}
                        if clip.get("exact_video_times"):
                            timeline = (job_source.frame_times(), 0)
                if export_segments:
                    reviewed = clip_index in reviewed_clips
                    if reviewed:
                        opts = {**opts, "mask": False}
                    opts = validated(opts, validation_labels)
                    mask_args = (mask_spec if reviewed else None, *timeline) if timeline is not None else ()
                    extract = lf.capture._prepare_clip(
                        {**opts, "video": input_path, "sparse_reviewed_masks": reviewed}, export_segments, *mask_args)
                else:
                    opts = validated_format(opts, validation_labels)
                    if opts["sequence_mode"] != "all":
                        apply_sequence_sampling(job_selection, opts, validation_labels)
                        frames = selection_snapshot(job_source, job_selection)
                        if not frames:
                            raise ValueError(empty_selection)
                        if key in composite_frames:
                            composite_frames[key] = array("Q", frames).tobytes()
                    extract = None
            except Exception as exc:
                if control.cancelled:
                    return None
                message = str(exc)
                if not message.startswith("video_extractor.naming_error_"):
                    message = export_failure.format(error=exc)
                results[key] = ExtractionResult(
                    0, "", None, message, segments, range_revision=range_revision,
                    selected_frames=composite_frames.get(key))
                if not keep_going:
                    return None
                continue
            planned.append((opts, segments, job_selection, job_source if extract is None else None, extract))
        return planned

    def plan_destinations(self, planned, results):
        composite_frames = self.composite_frames
        range_revision = self.range_revision
        keep_going = self.keep_going
        occupied = self.occupied
        overlap = self.overlap
        export_failure = self.export_failure
        targets = {}
        checked = []
        for job in planned:
            opts, segments, *_ = job
            key = opts["video"]
            try:
                dest = Path(opts["output"])
                if not dest.is_absolute() or not dest.name:
                    raise ValueError(occupied)
                dest = dest.resolve()
                occupied_target = dest.exists() and (
                    not dest.is_dir() or next(dest.iterdir(), None) is not None)
            except (OSError, ValueError, RuntimeError) as exc:
                results[key] = ExtractionResult(
                    0, "", None, export_failure.format(error=exc), segments, range_revision=range_revision,
                    selected_frames=composite_frames.get(key))
                if not keep_going:
                    return None, {}
                continue
            other = next((name for folder, name in targets.items()
                          if folder == dest or folder in dest.parents or dest in folder.parents), None)
            if other is not None:
                results[opts["video"]] = ExtractionResult(
                    0, "", None, overlap.format(Path(other).name), segments, range_revision=range_revision,
                    selected_frames=composite_frames.get(opts["video"]))
                return None, {}
            targets[dest] = key
            checked.append((job, dest, occupied_target))
        planned.clear()
        reserved = set(targets)
        replacements = {}
        for index, (job, dest, occupied_target) in enumerate(checked):
            if not occupied_target:
                continue
            opts, segments, *_ = job
            key = opts["video"]
            try:
                replacements[key] = str(next_output(dest, reserved, avoid_existing=True))
            except OSError as exc:
                results[key] = ExtractionResult(
                    0, "", None, export_failure.format(error=exc), segments, range_revision=range_revision,
                    selected_frames=composite_frames.get(key))
                if not keep_going:
                    return None, {}
                checked[index] = None
        if replacements:
            return None, replacements
        return checked, {}

    def execute_jobs(self, progress, checked, results):
        source = self.source
        composite_frames = self.composite_frames
        mask_spec = self.mask_spec
        range_revision = self.range_revision
        control = self.control
        keep_going = self.keep_going
        occupied = self.occupied
        empty_selection = self.empty_selection
        export_failure = self.export_failure
        progress.total = sum(item is not None for item in checked)
        for index, item in enumerate(checked):
            if item is None:
                continue
            (opts, segments, job_selection, job_source, extract), dest, _ = item
            checked[index] = None
            if control.cancelled:
                break
            key = opts["video"]
            progress.current = Path(key).name
            lf.ui.request_redraw()
            try:
                if dest.exists() and next(dest.iterdir(), None) is not None:
                    raise FileExistsError(f'{occupied} · {dest}')
                if extract is None:
                    mask_args = {"masks": mask_spec} if mask_spec is not None and job_source is source else {}
                    data = job_source.export_frames(
                        job_selection, str(dest), opts["format"], opts["quality"], control,
                        require_complete=True, **mask_args)
                    count, warning, review = data["written_frames"], "", None
                else:
                    count, warning, review = extract(str(dest), control)
                # A stop can interrupt SAM after images are written.
                stopped = control.cancelled
                if not count and not stopped:
                    raise RuntimeError(empty_selection)
                results[key] = ExtractionResult(
                    count, warning, None if stopped else review, "", segments, stopped,
                    range_revision=range_revision, selected_frames=composite_frames.get(key))
            except Exception as exc:
                message = export_failure.format(error=exc) if extract is None else str(exc)
                count = getattr(exc, "written_frames", 0)
                results[key] = ExtractionResult(
                    count, "", None, message, segments, control.cancelled, range_revision=range_revision,
                    selected_frames=composite_frames.get(key))
                if not keep_going:
                    break
            progress.finish_clip_progress()
