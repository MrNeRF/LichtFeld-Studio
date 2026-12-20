# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Review and propagate semantic people masks in Capture."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from typing import Any

import lichtfeld as lf

from ..bert_tokenizer import BertTokenizer
from ..preview_masking import DEFAULT_SEMANTIC_CONFIDENCE_PCT, PERSON_DESCRIPTION
from . import masks as mk


@cache
def _person_tokens() -> tuple[int, ...]:
    return tuple(BertTokenizer.load().encode(PERSON_DESCRIPTION))


@dataclass
class PeopleProposal:
    source: Any
    frame: int
    semantic: dict
    next_lens: int = 0
    masks: dict[int, lf.Tensor] = field(default_factory=dict)
    lens_frames: dict[int, int] = field(default_factory=dict)
    ready: bool = False
    limited: bool = False
    border_offset: int = 0
    adjusted_masks: dict[int, lf.Tensor] = field(default_factory=dict)
    color_revision: int = 0

    @property
    def preview_masks(self) -> dict[int, lf.Tensor]:
        return self.adjusted_masks if self.border_offset else self.masks


@dataclass
class PeopleRange:
    proposal: PeopleProposal
    selection: Any
    clip: int
    window: tuple[int, int]
    pending: list[int]
    lens_windows: dict[int, tuple[int, int]] = field(default_factory=dict)
    completed: dict[tuple[int, int], Any] = field(default_factory=dict)
    job: Any = None
    cancelled: bool = False

    def cancel(self) -> None:
        self.cancelled = True
        for job in self.completed.values():
            job.cancel()
        if self.job is not None:
            self.job.cancel()


class PeopleMaskingMixin:
    def _reset_people_masking(self) -> None:
        self.people_proposal: PeopleProposal | None = None
        self.people_status = ""
        self._people_range: PeopleRange | None = None

    def _people_ui_key(self) -> tuple:
        proposal = self.people_proposal
        return (id(proposal), proposal.ready if proposal is not None else False,
                proposal.border_offset if proposal is not None else 0,
                self.people_status, self._people_range is not None)

    def can_find_people(self) -> bool:
        color_rev = getattr(self, "color_revision", 0)
        return bool(self.stage == 3 and self.can_edit_masks() and self.source is not None
                    and not self.sam.busy and self._active_range_job is None
                    and not self.operator_mask_running()
                    and self._stroke is None and self.people_proposal is None
                    and 1 <= self.lens_count <= 2 and self.displayed[0] == self.frame
                    and getattr(self, "displayed_color_revision", color_rev) == color_rev
                    and self.mask_frame_is_kept(self.frame))

    def can_brush_people_proposal(self) -> bool:
        proposal = self.people_proposal
        return bool(proposal is not None and proposal.ready and self._people_context_matches(proposal))

    def _people_live_status(self, proposal: PeopleProposal) -> str:
        step = (proposal.next_lens + 1, self.lens_count) if self.lens_count > 1 else None
        return mk.sam_live_phase_text(self, lens_step=step)

    def find_people(self) -> None:
        if not self.can_find_people():
            return
        try:
            semantic = {"descriptions": [list(_person_tokens())],
                        "confidence": DEFAULT_SEMANTIC_CONFIDENCE_PCT / 100.0}
        except (OSError, EOFError, ValueError):
            self.people_status = lf.ui.tr("image_preview.sam_semantic_resource_error")
            self.touch()
            return
        lens_frames: dict[int, int] = {}
        resolver = getattr(self, "_source_frame_for_lens", None)
        for lens in range(min(2, max(1, int(getattr(self, "lens_count", 1))))):
            src_f = resolver(lens, self.frame) if callable(resolver) else self.frame
            if src_f is not None:
                lens_frames[lens] = int(src_f)
        proposal = PeopleProposal(
            self.source, self.frame, semantic,
            lens_frames=lens_frames,
            color_revision=getattr(self, "color_revision", 0),
        )
        self.people_proposal = proposal
        self._set_sam_enabled(self._mask_clip(self.frame), True)
        self.brush_cursor = None
        self.mask_show = True
        self.sam.phase = "queued"
        self.people_status = self._people_live_status(proposal)
        self.post(lambda: self._submit_people_lens(proposal))
        self.touch()

    def _proposal_lens_frame(self, proposal: PeopleProposal, lens: int) -> int | None:
        if lens in proposal.lens_frames:
            return proposal.lens_frames[lens]
        resolver = getattr(self, "_source_frame_for_lens", None)
        src_f = resolver(lens, proposal.frame) if callable(resolver) else proposal.frame
        if src_f is not None:
            proposal.lens_frames[lens] = int(src_f)
            return int(src_f)
        return None

    def _finish_people_proposal(self, proposal: PeopleProposal) -> None:
        if proposal.masks:
            self.sam.close()
            self.sam.mask = None
            self.sam.key = None
            proposal.ready = True
            if getattr(self, "mask_tool", None) not in ("paint", "erase"):
                self.mask_tool = "paint"
            self.people_status = lf.ui.tr("capture.people_limited" if proposal.limited else "image_preview.sam_ready")
            self.wells_rev += 1
        else:
            self.cancel_people()
            self.people_status = lf.ui.tr("image_preview.sam_semantic_no_matches")

    def _people_context_matches(self, proposal: PeopleProposal) -> bool:
        return (self.source is proposal.source and self.frame == proposal.frame
                and self.stage == 3 and self.can_edit_masks()
                and getattr(self, "color_revision", 0) == proposal.color_revision
                and self.mask_frame_is_kept(proposal.frame))

    def _submit_people_lens(self, proposal: PeopleProposal) -> None:
        if self.people_proposal is not proposal:
            return
        if not self._people_context_matches(proposal):
            self.cancel_people()
            return
        src_frame = None
        while proposal.next_lens < self.lens_count:
            src_frame = self._proposal_lens_frame(proposal, proposal.next_lens)
            if src_frame is not None:
                break
            proposal.next_lens += 1
        if proposal.next_lens >= self.lens_count or src_frame is None:
            self._finish_people_proposal(proposal)
            return
        lens = proposal.next_lens
        try:
            image = self._sam_preview_input(lens, src_frame)
            if image is None:
                raise ValueError(lf.ui.tr("image_preview.load_failed"))
            if not self.sam.submit(lens, src_frame, image, [], None, self._lens_shape(lens),
                                   semantic=proposal.semantic):
                raise RuntimeError(lf.ui.tr("capture.err_sam_failed"))
        except Exception as error:
            self.cancel_people()
            self.people_status = str(error)
            self.touch()

    def cancel_people(self) -> None:
        proposal, self.people_proposal = self.people_proposal, None
        if proposal is None and not self.people_status:
            return
        if proposal is not None and not proposal.ready:
            if self.sam.request or self.sam.phase == "queued":
                self.sam.close()
            self.sam.mask = None
            self.sam.key = None
        self.people_status = ""
        clip = self._mask_clip(self.frame)
        if (self._people_range is None
                and not self.has_sam_edit()
                and getattr(self, "mask_tool", None) not in ("sam", "box")):
            self._set_sam_enabled(clip, False)
        self.wells_rev += 1
        self.touch()

    def set_people_border_offset(self, offset: int) -> None:
        proposal = self.people_proposal
        if proposal is None or not proposal.ready or not self._people_context_matches(proposal):
            return
        offset = max(-6, min(6, offset))
        if offset == proposal.border_offset:
            return
        proposal.adjusted_masks = (
            {lens: lf.capture.offset_masked_boundary_u8(mask, offset) for lens, mask in proposal.masks.items()}
            if offset else {}
        )
        proposal.border_offset = offset
        self.wells_rev += 1
        self.touch()

    def people_preview_for(self, lens: int, frame: int) -> lf.Tensor | None:
        proposal = self.people_proposal
        if proposal is not None and proposal.ready and frame == proposal.frame and self._people_context_matches(proposal):
            return proposal.preview_masks.get(lens)
        return None

    def _merge_people_paint(self, lens: int, add: lf.Tensor | None, people: lf.Tensor) -> lf.Tensor:
        h, w = self._lens_shape(lens)
        return lf.capture.combine_paint_masked_u8(h, w, add, people, None)

    def apply_people(self) -> None:
        proposal = self.people_proposal
        if proposal is None or not proposal.ready or not self._people_context_matches(proposal):
            return
        self.brush_end()
        lens_targets = {}
        for lens in proposal.masks:
            src_f = self._proposal_lens_frame(proposal, lens)
            if src_f is not None:
                lens_targets[lens] = src_f
        if not lens_targets:
            self.cancel_people()
            return
        if self.extraction.people_masks_only(self):
            before = {lens: self.sam_single.get((lens, lens_targets[lens])) for lens in lens_targets}
            after = {lens: self._merge_people_paint(lens, before[lens], mask)
                     for lens, mask in proposal.preview_masks.items() if lens in lens_targets}

            def restore(owner, state):
                for lens, mask in state.items():
                    key = (lens, lens_targets[lens])
                    if mask is None:
                        owner.sam_single.pop(key, None)
                    else:
                        owner.sam_single[key] = mask

            memory = sum(mask.numel for state in (before, after) for mask in state.values() if mask is not None)
        else:
            before = {lens: self._brush_buffers("frame", lens, lens_targets[lens]) for lens in lens_targets}
            after = {}
            for lens, mask in proposal.preview_masks.items():
                if lens not in lens_targets:
                    continue
                add, erase = before[lens]
                after[lens] = (self._merge_people_paint(lens, add, mask), erase)

            def restore(owner, state):
                for lens, buffers in state.items():
                    owner._restore_brush_stroke("frame", lens, lens_targets[lens], buffers)

            memory = sum(add.numel for state in (before, after) for add, _ in state.values() if add is not None)

        self._record_mask_edit("capture.find_people", restore, before, after, memory)
        restore(self, after)
        self.cancel_people()
        self._update_coverage()
        self.lanes_rev += 1
        self.touch()

    def _people_lens_range_window(self, proposal: PeopleProposal, lens: int) -> tuple[int, int] | None:
        src_f = self._proposal_lens_frame(proposal, lens)
        if src_f is None:
            return None
        fc = self.source.frame_count(lens)
        if not (0 <= src_f < fc):
            return None
        if not self.capture_range.is_time_kept(self.source.frame_time(lens, src_f), 1e-3):
            return None
        clip = self._mask_clip(proposal.frame)
        if self.clips:
            span = self._clip_span(clip) or (0, len(self.frame_times))
            kept = self.clip_kept_frames(span)
            if kept is None or not (kept[0] <= src_f < kept[1]):
                return None
            return kept[0], kept[1] - 1
        tl = self._active_timeline_lens() if hasattr(self, "_active_timeline_lens") else 0
        if lens == tl:
            span = (0, len(self.frame_times))
            kept = self.clip_kept_frames(span)
            if kept is None or not (kept[0] <= src_f < kept[1]):
                return None
            return kept[0], kept[1] - 1
        first = 0
        stop = fc
        while first < stop and not self.capture_range.is_time_kept(self.source.frame_time(lens, first), 1e-3):
            first += 1
        while first < stop and not self.capture_range.is_time_kept(self.source.frame_time(lens, stop - 1), 1e-3):
            stop -= 1
        if not (first <= src_f < stop):
            return None
        return first, stop - 1

    def _people_range_window(self, proposal: PeopleProposal) -> tuple[int, int] | None:
        clip = self._mask_clip(proposal.frame)
        span = self._clip_span(clip) or (0, len(self.frame_times))
        kept = self.clip_kept_frames(span)
        if kept is None or not kept[0] <= proposal.frame < kept[1]:
            return None
        for lens in proposal.masks:
            if self._people_lens_range_window(proposal, lens) is None:
                return None
        return kept[0], kept[1] - 1

    def can_track_people_range(self) -> bool:
        proposal = self.people_proposal
        return bool(proposal is not None and proposal.ready and self._people_context_matches(proposal)
                    and self._active_range_job is None and self._people_range_window(proposal) is not None)

    def apply_people_range(self) -> None:
        if not self.can_track_people_range():
            return
        proposal = self.people_proposal
        clip = self._mask_clip(proposal.frame)
        if any((clip, lens) in self.mask_range_jobs for lens in proposal.masks):
            tr = lf.ui.tr
            apply = tr("common.apply")

            def confirm(button):
                if button == apply and self.people_proposal is proposal and self.can_track_people_range():
                    self._start_people_range(proposal)

            lf.ui.confirm_dialog(tr("capture.mask_apply_range"), tr("capture.people_propagate"),
                                 [apply, tr("common.cancel")], confirm)
            return
        self._start_people_range(proposal)

    def _start_people_range(self, proposal: PeopleProposal) -> None:
        window = self._people_range_window(proposal)
        if window is None:
            return
        lens_windows: dict[int, tuple[int, int]] = {}
        for lens in sorted(proposal.masks):
            lw = self._people_lens_range_window(proposal, lens)
            if lw is None:
                return
            lens_windows[lens] = lw
        clip = self._mask_clip(proposal.frame)
        pending = sorted(proposal.masks)
        self._people_range = PeopleRange(
            proposal, self._copy_capture_range(), clip, window, pending, lens_windows=lens_windows
        )
        self._active_range_job = (clip, pending[0])
        self.mask_range_status = {}
        self.error = ""
        self.cancel_people()

    def _poll_people_range(self) -> bool:
        tracking = self._people_range
        if tracking.job is not None:
            status = tracking.job.status()
            lens_total = max(1, len(tracking.proposal.masks))
            if not status.get("done", False):
                progress = (len(tracking.completed) + float(status.get("progress", 0.0))) / lens_total
                update = {
                    **status,
                    "progress": progress,
                    "lens_index": min(lens_total, len(tracking.completed) + 1),
                    "lens_total": lens_total,
                }
                changed = update != self.mask_range_status
                self.mask_range_status = update
                return changed
            if tracking.cancelled or status.get("cancelled") or status.get("error"):
                if not tracking.cancelled and status.get("error"):
                    self._people_range_failed("capture.err_mask_tracking", status["error"])
                else:
                    self._discard_people_range()
                return True
            tracking.completed[self._active_range_job] = tracking.job
            # Refresh masked coverage progressively as each lens finishes while keeping
            # mask_range_jobs atomic until all lenses succeed.
            self._update_coverage()
            self.wells_rev += 1
            self.lanes_rev += 1
            tracking.job = None

        if (
            tracking.cancelled
            or self.source is not tracking.proposal.source
            or getattr(self, "color_revision", 0) != tracking.proposal.color_revision
        ):
            self._discard_people_range()
            return True
        if self.sam.busy:
            return False
        if not tracking.pending:
            self.mask_range_jobs.update(tracking.completed)
            self._enable_tracked_clip(tracking.clip)
            self._people_range = None
            self._active_range_job = None
            self.mask_range_status = {}
            self._update_coverage()
            self.wells_rev += 1
            self.lanes_rev += 1
            return True

        lens = tracking.pending.pop(0)
        self._active_range_job = (tracking.clip, lens)
        mask = tracking.proposal.masks[lens]
        seed_frame = self._proposal_lens_frame(tracking.proposal, lens)
        if seed_frame is None:
            seed_frame = tracking.proposal.frame
        lens_window = tracking.lens_windows.get(lens, tracking.window)
        try:
            tracking.job = self._launch_mask_range(
                lens, seed_frame, lens_window,
                selection=tracking.selection,
                seed_mask=mask.reshape([1, 1, *mask.shape]),
                reviewed_border_offset=tracking.proposal.border_offset,
            )
        except Exception as error:
            self._people_range_failed("capture.err_mask_tracking_failed", error)
        return True

    def _people_range_failed(self, key: str, error) -> None:
        proposal = self._people_range.proposal
        self._discard_people_range()
        self.error = lf.ui.tr(key).format(error=error)
        if self._people_context_matches(proposal):
            self.people_proposal = proposal
            self.people_status = lf.ui.tr("capture.people_limited" if proposal.limited else "image_preview.sam_ready")
            self.wells_rev += 1

    def _discard_people_range(self) -> None:
        self._people_range.cancel()
        self._people_range = None
        self._active_range_job = None
        self.mask_range_status = {}
        self._update_coverage()

    def _poll_people_proposal(self, updated: bool) -> bool:
        changed = False
        proposal = self.people_proposal
        if proposal is not None and not self._people_context_matches(proposal):
            self.cancel_people()
            proposal = None
            changed = True
        if updated and proposal is not None and not proposal.ready:
            if self.sam.phase == "error":
                error = self.sam.error
                self.cancel_people()
                self.people_status = error
            else:
                proposal.limited |= self.sam.semantic_limited
                if self.sam.mask is not None and mk.any_nonzero(self.sam.mask):
                    proposal.masks[proposal.next_lens] = self.sam.mask
                proposal.next_lens += 1
                if proposal.next_lens < self.lens_count:
                    self._submit_people_lens(proposal)
                    if self.people_proposal is proposal and not proposal.ready:
                        self.people_status = self._people_live_status(proposal)
                else:
                    self._finish_people_proposal(proposal)
            return True
        if proposal is not None and not proposal.ready:
            if not self.sam.request and not self.sam.busy:
                self.cancel_people()
                return True
            live = self._people_live_status(proposal)
            if live != self.people_status:
                self.people_status = live
                changed = True
        return changed
