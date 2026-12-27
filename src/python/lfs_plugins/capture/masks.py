# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unified masking helpers for Capture (pure lf.Tensor + lf.capture C++ ops, zero numpy)."""

from __future__ import annotations

import os
import time
from typing import Any

from _lfs_path_io import Path

import lichtfeld as lf

PREVIEW_PX = 364
ENGINE_CIRCLE_FRAC = 0.455


def _capture_shortcut(action_name: str) -> str:
    keymap = getattr(lf, "keymap", None)
    if keymap is None:
        return ""
    try:
        action = getattr(keymap.Action, action_name, None)
        mode = getattr(keymap.ToolMode, "CAPTURE", None)
        if action is None or mode is None:
            return ""
        return keymap.get_trigger_description(action, mode) or ""
    except (AttributeError, RuntimeError, TypeError):
        return ""


def _tooltip_with_shortcut(key: str, action_name: str | None = None) -> str:
    text = lf.ui.tr(key)
    if not action_name:
        return text
    trigger = _capture_shortcut(action_name)
    return f"{text} ({trigger})" if trigger else text


def effective_mask_tool(s) -> str:
    tool = getattr(s, "mask_tool", "paint")
    sam_enabled = getattr(s, "sam_enabled_for", None)
    if tool in ("sam", "box") and callable(sam_enabled) and not sam_enabled(s.frame):
        return "paint"
    return tool


def bind_mask_tools(model, state, *, available=lambda: True) -> None:
    for name, key in (
        ("find_people", "capture.find_people"),
        ("find_people_hint", "capture.find_people_hint"),
        ("apply_people", "image_preview.sam_approve"),
        ("cancel_people", "common.cancel"),
        ("set_tool_sam", "capture.tool_sam_click"),
        ("set_tool_sam_hint", "capture.tool_sam_click_hint"),
        ("set_tool_box", "capture.tool_box"),
        ("set_tool_box_hint", "capture.tool_box_hint"),
        ("set_tool_paint", "capture.mask_brush"),
        ("set_tool_erase", "capture.mask_erase"),
        ("apply_mask_range", "capture.mask_apply_range"),
        ("cancel_mask_range", "capture.mask_cancel_range"),
        ("remove_mask_box", "capture.remove_box"),
        ("clear_sam", "capture.btn_clear_sam"),
        ("clear_sam_hint", "capture.clear_sam_hint"),
        ("clear_paint", "capture.btn_clear"),
        ("clear_paint_hint", "capture.clear_paint_hint"),
        ("toggle_overlay", "capture.mask_overlay"),
        ("circle_help", "capture.mask_lens_circle_hint"),
        ("rim_help", "capture.mask_rim_hint"),
        ("operator_help", "capture.mask_operator_hint"),
        ("sam2_help", "capture.mask_sam2_hint"),
        ("run_operator_mask_hint", "capture.mask_operator_run_hint"),
        ("cancel_operator_mask", "capture.mask_operator_stop"),
    ):
        model.bind_func(name + "_label", lambda key=key: lf.ui.tr(key))
    for name, key, action_name in (
        ("set_tool_paint_hint", "capture.mask_brush_hint", "CAPTURE_MASK_BRUSH"),
        ("set_tool_erase_hint", "capture.mask_erase_hint", "CAPTURE_MASK_ERASE"),
        ("toggle_overlay_hint", "capture.mask_overlay_hint", "CAPTURE_TOGGLE_MASK_OVERLAY"),
    ):
        model.bind_func(
            name + "_label",
            lambda key=key, action_name=action_name: _tooltip_with_shortcut(key, action_name),
        )
    def _can_brush_tools() -> bool:
        s = state()
        if not s.mask_edit_locked():
            return True
        return bool(getattr(s, "people_proposal", None) is not None and s.people_proposal.ready)

    model.bind_func("show_mask_tools", lambda: available() and state().stage == 3 and state().timeline_mode == "mask")
    model.bind_func("mask_tools_ready", lambda: state().can_edit_masks())
    model.bind_func("can_find_people", lambda: state().can_find_people())
    model.bind_func("people_proposal_active", lambda: state().people_proposal is not None)
    model.bind_func("mask_edit_locked", lambda: state().mask_edit_locked())
    model.bind_func("can_track_people_range", lambda: state().can_track_people_range())
    model.bind_func("people_range_label", lambda: lf.ui.tr("capture.people_propagate"))
    model.bind_event("apply_people_range", lambda *_args: state().apply_people_range())
    model.bind_func("people_ready", lambda: state().people_proposal is not None and state().people_proposal.ready)
    model.bind_func("people_busy", lambda: state().people_proposal is not None and not state().people_proposal.ready)
    model.bind_func("people_status", lambda: state().people_status)
    model.bind("people_border", lambda: people_border(state()),
               lambda value: state().set_people_border_offset(round(float(value))))
    model.bind_func("people_border_text", lambda: lf.ui.tr("capture.mask_size_pixels").format(
        size=f"{people_border(state()):+d}" if people_border(state()) else "0"))
    model.bind_event("find_people", lambda *_args: state().find_people())
    model.bind_event("apply_people", lambda *_args: state().apply_people())
    model.bind_event("cancel_people", lambda *_args: state().cancel_people())
    model.bind_func("tool_brushing", lambda: _can_brush_tools() and effective_mask_tool(state()) in ("paint", "erase"))
    model.bind_func("mask_overlay_on", lambda: state().mask_show)
    model.bind("brush_px", lambda: state().brush_px, lambda value: state().set_brush_px(float(value)))
    model.bind("mask_alpha", lambda: state().mask_alpha, lambda value: state().set_mask_alpha(float(value)))
    model.bind_func("brush_text", lambda: lf.ui.tr("capture.mask_size_pixels").format(size=round(state().brush_px)))
    model.bind_func("brush_tool_label", lambda: lf.ui.tr(
        "capture.mask_erase" if effective_mask_tool(state()) == "erase" else "capture.mask_brush"))
    model.bind_func("apply_mask_range_hint", lambda: lf.ui.tr(
        "capture.mask_apply_range_hint" if state().has_sam_edit() else "capture.err_need_sam_seed"))
    model.bind_func("tool_sam", lambda: not state().mask_edit_locked() and effective_mask_tool(state()) == "sam")
    model.bind_func("tool_box", lambda: not state().mask_edit_locked() and effective_mask_tool(state()) == "box")
    model.bind_func("tool_paint", lambda: _can_brush_tools() and effective_mask_tool(state()) == "paint")
    model.bind_func("tool_erase", lambda: _can_brush_tools() and effective_mask_tool(state()) == "erase")
    for tool in ("sam", "box", "paint", "erase"):
        model.bind_event(f"set_tool_{tool}", lambda *_args, tool=tool: state().set_mask_tool(tool))
    for scope in ("static", "frame"):
        model.bind_func("scope_" + scope, lambda scope=scope: state().paint_scope == scope)
        model.bind_event(f"set_scope_{scope}", lambda *_args, scope=scope: state().set_paint_scope(scope))
    model.bind_event("clear_paint", lambda *_args: state().clear_paint())
    model.bind_func("can_clear_all_masks", lambda: (
        state().can_edit_masks()
        and state()._people_range is None and state()._active_range_job is None
        and not state().operator_mask_running()
        and (state().has_any_mask() or (state().auto_operator_mask and state().operator_mask_supported()))
    ))
    model.bind_func("can_clear_frame_masks", lambda: (
        state().can_edit_masks()
        and not state().mask_edit_locked()
        and state().has_frame_mask()
    ))
    model.bind_event("clear_all_masks", lambda *_args: state().clear_all_masks())
    model.bind_event("clear_frame_masks", lambda *_args: state().clear_frame_masks())
    model.bind_event("toggle_overlay", lambda *_args: state().toggle_mask_overlay())

    def people_only():
        s = state()
        extraction = getattr(s, "extraction", None)
        return bool(extraction and extraction.people_masks_only(s))

    model.bind_func("people_masks_only", people_only)
    model.bind_func("fisheye_masks", lambda: not people_only() and state().is_fisheye)
    model.bind_func("rig_masks", lambda: state().operator_mask_supported())
    model.bind_func("operator_mask_job_supported", lambda: state().operator_mask_job_supported())
    model.bind("auto_operator_mask", lambda: state().auto_operator_mask,
               lambda enabled: state().set_auto_operator_mask(enabled))
    model.bind_func("operator_mask_running", lambda: state().operator_mask_running())
    model.bind_func("operator_mask_ready", lambda: state().operator_mask_has_result())
    model.bind_func("operator_mask_has_progress", lambda: operator_mask_has_progress(state()))
    model.bind_func("operator_mask_progress", lambda: str(operator_mask_progress(state())))
    model.bind_func("operator_mask_status", lambda: operator_mask_status_text(state()))
    model.bind_func("can_run_operator_mask", lambda: state().can_run_operator_mask())
    model.bind_func("run_operator_mask_label", lambda: lf.ui.tr(
        "capture.mask_operator_rerun" if state().operator_mask_has_result() else "capture.mask_operator_run"))
    model.bind_event("run_operator_mask", lambda *_args: state().start_operator_mask())
    model.bind_event("cancel_operator_mask", lambda *_args: state().cancel_operator_mask())
    for name in ("circle", "rim", "operator"):
        model.bind("preset_" + name,
                   lambda name=name: (state().sam_enabled_for(state().frame) if name == "operator"
                                      else bool(state().mask_presets.get(name))),
                   lambda enabled, name=name: state().set_mask_preset(name, bool(enabled)))
    model.bind_func("track_running", lambda: state()._people_range is not None or track_runs_on_current_clip(state()))
    model.bind_func("sam_busy", lambda: (
        state()._people_range is None
        and not track_runs_on_current_clip(state())
        and state().people_proposal is None
        and state().sam.busy
        and (state().sam.key is None or state()._mask_clip(state().sam.key[1]) == state()._mask_clip(state().frame))
    ))
    model.bind_func("sam_has_download_progress", lambda: sam_download_progress(state())[0])
    model.bind_func("sam_download_progress", lambda: str(sam_download_progress(state())[1]))
    model.bind_func("has_sam_edit", lambda: state().has_sam_edit())
    model.bind_func("can_track_range", lambda: state().can_track_mask_range())
    model.bind_func("track_mask_progress", lambda: str(float(state().mask_range_status.get("progress", 0.0))))
    model.bind_func("sam_tool_status", lambda: sam_tool_status(state()))
    model.bind_func("has_mask_box", lambda: state().has_mask_box())
    model.bind_event("remove_mask_box", lambda *_args: state().remove_mask_box())
    model.bind_event("clear_sam", lambda *_args: state().clear_sam())
    model.bind_event("apply_mask_range", lambda *_args: state().apply_mask_range())
    model.bind_event("cancel_mask_range", lambda *_args: state().cancel_mask_range())


def people_border(s) -> int:
    return s.people_proposal.border_offset if s.people_proposal is not None else 0


def track_runs_on_current_clip(s) -> bool:
    return s._active_range_job is not None and s._active_range_job[0] == s._mask_clip(s.frame)


def operator_mask_progress(s) -> float:
    st = getattr(s, "operator_mask_status", None) or {}
    return max(0.0, min(1.0, float(st.get("progress", 0.0) or 0.0)))


def operator_mask_has_progress(s) -> bool:
    if not s.operator_mask_running():
        return False
    st = getattr(s, "operator_mask_status", None) or {}
    return str(st.get("phase") or "") in ("locating", "tracking") or operator_mask_progress(s) > 0.0


def operator_mask_status_text(s) -> str:
    if s.operator_mask_running():
        st = getattr(s, "operator_mask_status", None) or {}
        phase = str(st.get("phase") or "loading")
        clip_count = int(st.get("clip_count", 0) or 0)
        clip_index = int(st.get("clip_index", 0) or 0)
        prefix = (
            lf.ui.tr("capture.operator_clip_prefix").format(current=clip_index + 1, total=clip_count) + " · "
            if clip_count > 1
            else ""
        )
        completed = int(st.get("completed", 0) or 0)
        total = int(st.get("total", 0) or 0)
        pct = int(round(100.0 * operator_mask_progress(s)))
        if phase == "loading":
            return f"{prefix}{lf.ui.tr('capture.operator_phase_loading')}"
        if phase == "locating":
            base = lf.ui.tr("capture.operator_phase_locating")
            return f"{prefix}{base} · {completed:,} / {total:,}" if total > 0 else f"{prefix}{base}"
        base = lf.ui.tr("capture.operator_phase_tracking")
        lens_txt = lf.ui.tr("capture.operator_lens_label").format(lens=int(st.get("lens", 0) or 0) + 1)
        if total > 0:
            return f"{prefix}{base} · {lens_txt} · {completed:,} / {total:,} ({pct}%)"
        return f"{prefix}{base} ({pct}%)"
    if s.operator_mask_has_terminal_status():
        res = str(getattr(s, "operator_mask_result_status", "") or "")
        if res == "masked":
            count = s.operator_mask_frame_count()
            if count > 0:
                return lf.ui.tr("capture.operator_frames_masked").format(count=f"{count:,}")
            return lf.ui.tr("capture.operator_masked")
        key = {
            "partial": "capture.operator_partial",
            "not_found": "capture.operator_not_found",
            "missing_weights": "capture.operator_missing_weights",
            "failed": "capture.operator_failed",
        }.get(res)
        if key:
            return lf.ui.tr(key)
    return ""


def sam_download_progress(s) -> tuple[bool, float]:
    sam = getattr(s, "sam", None)
    if sam is None:
        return (False, 0.0)
    phase = getattr(sam, "phase", "")
    total = int(getattr(sam, "download_total", 0) or 0)
    done = int(getattr(sam, "download_done", 0) or 0)
    if phase in ("downloading", "verifying") and total > 0:
        return (True, max(0.0, min(1.0, float(done) / float(total))))
    return (False, 0.0)


def sam_live_phase_text(s, *, lens_step: tuple[int, int] | None = None) -> str:
    sam = getattr(s, "sam", None)
    phase = str(getattr(sam, "phase", "") or "")
    dl_model = str(getattr(sam, "download_model", "") or "")
    dl_done = int(getattr(sam, "download_done", 0) or 0)
    dl_total = int(getattr(sam, "download_total", 0) or 0)
    if phase in ("waiting", "downloading", "verifying"):
        base = lf.ui.tr(f"image_preview.sam_{phase}")
        if dl_model:
            base = f"{base} ({dl_model})"
        if dl_total > 0:
            pct = min(100, int(round(100.0 * dl_done / dl_total)))
            if phase == "downloading":
                done_mb = dl_done / (1024.0 * 1024.0)
                total_mb = dl_total / (1024.0 * 1024.0)
                return f"{base} · {pct}% ({done_mb:.0f} / {total_mb:.0f} MB)"
            return f"{base} · {pct}%"
        return base
    phase_key = {
        "loading": "image_preview.sam_loading",
        "encoding": "image_preview.sam_encoding",
        "predicting": "image_preview.sam_predicting",
        "rendering": "image_preview.sam_rendering",
        "closing": "image_preview.sam_closing",
        "queued": "image_preview.sam_loading" if lens_step is None else "image_preview.sam_predicting",
        "running": "image_preview.sam_loading" if lens_step is None else "image_preview.sam_predicting",
    }.get(phase, "image_preview.sam_loading")
    label = lf.ui.tr(phase_key)
    if lens_step is not None and lens_step[1] > 1 and phase not in ("loading", "closing"):
        return f"{label} ({lens_step[0]}/{lens_step[1]})"
    return label


def sam_tool_status(s) -> str:
    if getattr(s, "_people_range", None) is not None or track_runs_on_current_clip(s):
        st = getattr(s, "mask_range_status", None) or {}
        stage = str(st.get("stage") or "").strip().lower()
        base = {
            "preparing": "Preparing frames",
            "staging": "Staging frames",
            "patches": "Extracting patches",
            "motion": "Analyzing motion",
            "seed": "Seeding subject",
            "forward": "Tracking forward",
            "reverse": "Tracking reverse",
            "writing": "Writing masks",
        }.get(stage, lf.ui.tr("image_preview.sam_tracking"))
        lens_idx = int(st.get("lens_index", 0) or 0)
        lens_tot = int(st.get("lens_total", 0) or 0)
        if lens_tot > 1 and lens_idx > 0:
            base = f"{base} ({lens_idx}/{lens_tot})"
        prog = float(st.get("progress", 0.0) or 0.0)
        completed = int(st.get("completed", 0) or 0)
        total = int(st.get("total", 0) or 0)
        pct = max(0, min(100, int(round(100.0 * prog))))
        if total > 0:
            return f"{base} · {pct}% ({completed:,} / {total:,})"
        if pct > 0:
            return f"{base} · {pct}%"
        return base
    if s.sam.key is not None and s._mask_clip(s.sam.key[1]) != s._mask_clip(s.frame):
        return ""
    if s.sam.phase == "error":
        return lf.ui.tr("capture.err_mask_tracking").format(error=s.sam.error)
    if s.sam.busy:
        return sam_live_phase_text(s)
    if s.tracked_mask_count():
        return lf.ui.tr("image_preview.sam_tracked")
    if s.sam.phase == "ready" and s.has_sam_edit():
        return lf.ui.tr("image_preview.sam_ready")
    return ""


def lens_circle(cx: float, cy: float, width: int, height: int,
                out_w: int = PREVIEW_PX, out_h: int = PREVIEW_PX,
                radius_fraction: float = ENGINE_CIRCLE_FRAC) -> lf.Tensor:
    """CPU uint8 [out_h, out_w] valid-pixel circle (255=valid, 0=masked)."""
    if width <= 0 or height <= 0:
        return lf.Tensor.full([out_h, out_w], 255.0, dtype="uint8", device="cpu")
    cxl = float(cx) * float(out_w) / float(width)
    cyl = float(cy) * float(out_h) / float(height)
    return lf.capture.build_fisheye_circle_mask(int(out_w), int(out_h), cxl, cyl, float(radius_fraction))


def zero_mask(h: int, w: int) -> lf.Tensor:
    return lf.Tensor.zeros([int(h), int(w)], dtype="uint8", device="cpu")


def any_nonzero(mask: lf.Tensor | None) -> bool:
    return mask is not None and bool(lf.capture.mask_any_nonzero(mask))


def overlay_to_masked(overlay: Any, out_h: int, out_w: int) -> lf.Tensor | None:
    if overlay is None:
        return None
    return lf.capture.overlay_to_masked_u8(overlay, int(out_h), int(out_w))


def valid_to_masked(valid_mask: Any, out_h: int, out_w: int) -> lf.Tensor | None:
    if valid_mask is None:
        return None
    return lf.capture.valid_to_masked_u8(valid_mask, int(out_h), int(out_w))


def paint_buffer_for_frame(mask: lf.Tensor | None, h: int, w: int) -> lf.Tensor:
    if mask is not None:
        mh, mw = mask.shape
        # Ignore a one-pixel difference from rounding the preview aspect.
        same_aspect = abs(mw * h - w * mh) <= max(mw, w, mh, h)
        if h <= mh and w <= mw and same_aspect:
            return mask
        resized = lf.capture.combine_paint_masked_u8(h, w, mask)
        if resized is not None:
            return resized
    return zero_mask(h, w)


def stamp_segment(mask: lf.Tensor, p0: tuple[float, float], p1: tuple[float, float],
                  radius_fraction: float, value: bool, clip_valid: lf.Tensor | None = None) -> None:
    h, w = mask.shape
    lf.capture.stamp_brush_segment(
        mask, float(p0[0] * w), float(p0[1] * h), float(p1[0] * w), float(p1[1] * h),
        float(radius_fraction * max(h, w)), bool(value), clip_valid,
    )


def coverage(h: int, w: int, circle_valid: lf.Tensor | None,
             occluder_masked: lf.Tensor | None,
             sam_masked: lf.Tensor | None,
             paint_masked: lf.Tensor | None = None) -> dict[str, float]:
    return dict(lf.capture.mask_coverage(int(h), int(w), circle_valid, occluder_masked, sam_masked, paint_masked))


def compose_mask_well(
    frame_rgb: lf.Tensor,
    circle_valid: lf.Tensor | None,
    occluder_masked: lf.Tensor | None,
    sam_masked: lf.Tensor | None,
    alpha: float,
    error_rgb: tuple[float, float, float],
    warning_rgb: tuple[float, float, float],
    show_overlay: bool = True,
    points: list[tuple[float, float, bool]] = (),
    box: tuple[float, float, float, float] | None = None,
    paint_masked: lf.Tensor | None = None,
    static_masked: lf.Tensor | None = None,
) -> lf.Tensor:
    return lf.capture.compose_mask_well(
        frame_rgb=frame_rgb,
        circle_valid=circle_valid,
        occluder_masked=occluder_masked,
        sam_masked=sam_masked,
        paint_masked=paint_masked,
        static_masked=static_masked,
        alpha=float(alpha),
        error_rgb=[float(error_rgb[0]), float(error_rgb[1]), float(error_rgb[2])],
        warning_rgb=[float(warning_rgb[0]), float(warning_rgb[1]), float(warning_rgb[2])],
        show_overlay=bool(show_overlay),
        show_training_view=False,
        points=[(float(x), float(y), bool(p)) for (x, y, p) in points],
        box=[float(box[0]), float(box[1]), float(box[2]), float(box[3])] if box is not None else None,
    )


def build_capture_mask_spec(
    *,
    enable_lens_circle: bool,
    enable_rim_occluder: bool,
    lens_count: int,
    lens_shapes: list[tuple[int, int]],
    static_paint: list[lf.Tensor | None],
    static_erase: list[lf.Tensor | None] | None = None,
    clip_paint=(),
    clip_erase=(),
    frame_add: dict[tuple[int, int], lf.Tensor],
    frame_erase: dict[tuple[int, int], lf.Tensor],
    sam_single_masks: dict[tuple[int, int], lf.Tensor],
    range_jobs: dict[tuple[int, int], Any],
    rim_occluders: list[lf.Tensor | None] | None = None,
    lens_circle_radius_fraction: float = ENGINE_CIRCLE_FRAC,
    lens_circle_radius_fractions: list[float] | tuple[float, ...] | None = None,
) -> Any:
    """Build native lf.capture.CaptureMaskSpec fed into SLAM tracking AND COLMAP export."""
    spec = lf.capture.CaptureMaskSpec()
    spec.enable_lens_circle = bool(enable_lens_circle)
    spec.lens_circle_radius_fraction = float(lens_circle_radius_fraction)
    if lens_circle_radius_fractions and hasattr(spec, "set_lens_circle_radius_fraction"):
        for lens_idx, frac in enumerate(lens_circle_radius_fractions):
            if frac is not None:
                spec.set_lens_circle_radius_fraction(lens_idx, float(frac))
    spec.enable_rim_occluder = bool(enable_rim_occluder)

    for lens in range(min(2, max(1, lens_count))):
        h, w = lens_shapes[lens] if lens < len(lens_shapes) else (PREVIEW_PX, PREVIEW_PX)
        st = static_paint[lens] if lens < len(static_paint) else None
        st_erase = static_erase[lens] if (static_erase is not None and lens < len(static_erase)) else None
        occ = (
            rim_occluders[lens]
            if (enable_rim_occluder and rim_occluders is not None and lens < len(rim_occluders))
            else None
        )
        if any_nonzero(st) or any_nonzero(occ):
            valid_st = lf.capture.combine_masks_to_valid_u8(h, w, st, None, st_erase, occ)
            spec.set_static_lens_mask(lens, valid_st)
        if any_nonzero(st_erase) and hasattr(spec, "set_static_lens_unmask"):
            spec.set_static_lens_unmask(lens, st_erase)

        clip_layers = []
        for span, paint in clip_paint:
            if span is not None and any_nonzero(paint[lens]):
                first, stop = span
                clip_layers.append((first, stop, paint[lens]))
                valid = lf.capture.combine_masks_to_valid_u8(h, w, paint[lens], None, None, None)
                spec.set_clip_mask(lens, first, stop, valid)

        clip_erase_layers = []
        for span, erase in clip_erase:
            if span is not None and any_nonzero(erase[lens]):
                first, stop = span
                clip_erase_layers.append((first, stop, erase[lens]))
                if hasattr(spec, "set_clip_unmask"):
                    spec.set_clip_unmask(lens, first, stop, erase[lens])

        tracked_frames = {}
        for (_, job_lens), job in range_jobs.items():
            if job_lens == lens:
                job.populate_mask_spec(spec)
                tracked_frames.update((int(index), job) for index in job.mask_paths())

        per_frame_keys = {f for (l, f) in frame_add.keys() if l == lens} | {
            f for (l, f) in frame_erase.keys() if l == lens
        }
        per_frame_keys |= {f for (l, f) in sam_single_masks.keys() if l == lens}

        for frame_idx in sorted(per_frame_keys):
            add = frame_add.get((lens, frame_idx))
            erase = frame_erase.get((lens, frame_idx))
            sam = sam_single_masks.get((lens, frame_idx))
            has_add = any_nonzero(add)
            has_erase = any_nonzero(erase)
            has_sam = any_nonzero(sam)

            tracked_masked = None
            if frame_idx in tracked_frames:
                pm = tracked_frames[frame_idx].preview_mask(int(frame_idx))
                if pm is not None:
                    tracked_masked = valid_to_masked(pm, h, w)

            # If only tracked SAM exists (no brush edits), keep the native disk PNG path untouched
            if tracked_masked is not None and not has_add and not has_erase and not has_sam:
                continue

            # Combine any active per-frame layers
            if has_add or has_erase or has_sam or tracked_masked is not None:
                if has_add or has_erase or has_sam:
                    spec.set_frame_mask_path(lens, int(frame_idx), "")
                # Combine SAM (tracked or single) with per-frame brush add/erase
                sam_combined = tracked_masked if tracked_masked is not None else sam
                if tracked_masked is not None and has_sam:
                    # Combine both SAM sources
                    valid_tmp = lf.capture.combine_masks_to_valid_u8(h, w, tracked_masked, sam, None, None)
                    sam_combined = valid_to_masked(valid_tmp, h, w)
                active_st_erase = st_erase
                for first, stop, c_erase in clip_erase_layers:
                    if first <= frame_idx < stop:
                        active_st_erase = c_erase
                        break
                combined_erase = erase
                if has_erase and any_nonzero(active_st_erase):
                    combined_erase = lf.capture.combine_paint_masked_u8(h, w, active_st_erase, erase, None)
                elif any_nonzero(active_st_erase):
                    combined_erase = active_st_erase
                painted_static = st
                if has_erase:
                    for first, stop, paint in clip_layers:
                        if first <= frame_idx < stop:
                            painted_static = paint
                            break
                    if occ is not None:
                        painted_static = (
                            lf.capture.combine_paint_masked_u8(h, w, painted_static, occ, None)
                            if painted_static is not None else occ
                        )
                valid_frame = lf.capture.combine_masks_to_valid_u8(
                    h, w, painted_static if has_erase else None, add, combined_erase, sam_combined
                )
                spec.set_frame_mask(
                    lens, int(frame_idx), valid_frame,
                    replaces_static=has_erase,
                    unmask=erase if has_erase else None,
                )

    return spec


_SAM_BUSY_PHASES = frozenset((
    "queued", "waiting", "downloading", "verifying",
    "loading", "encoding", "predicting", "rendering",
    "closing", "tracking", "storing", "saving",
))


class SamBridge:
    """Single-frame proposal via the native assisted-masking worker."""

    def __init__(self, work_dir: str):
        self.work_dir = work_dir
        os.makedirs(work_dir, exist_ok=True)
        self.request = 0
        self.key: tuple[int, int] | None = None
        self.phase = "idle"
        self.error = ""
        self.download_model = ""
        self.download_done = 0
        self.download_total = 0
        self.status_rev = 0
        self.mask: lf.Tensor | None = None
        self.scores: list[float] = []
        self.semantic_limited = False
        self.points: list[tuple[float, float, bool]] = []
        self.box: tuple[float, float, float, float] | None = None
        self.submitted_at = 0.0
        self.ready_ms = 0.0
        self._shape = (PREVIEW_PX, PREVIEW_PX)
        self._closing = False
        self._closing_request = 0
        self._close_pending = False

    @property
    def busy(self) -> bool:
        return (
            self._close_pending
            or self._closing
            or self.phase in ("queued", "running")
            or self.phase in _SAM_BUSY_PHASES
        )

    def submit(
        self,
        lens: int,
        frame_idx: int,
        image: str | bytes | lf.Tensor,
        points: list[tuple[float, float, bool]],
        box: tuple[float, float, float, float] | None,
        out_shape: tuple[int, int],
        *,
        semantic: dict | None = None,
    ) -> int:
        if isinstance(image, (str, bytes)) and not image:
            raise ValueError(lf.ui.tr("image_preview.load_failed"))
        if isinstance(image, str):
            img_path = image
        else:
            os.makedirs(self.work_dir, exist_ok=True)
            stem = os.path.join(self.work_dir, f"lens{lens}_frame{frame_idx:05d}")
            if isinstance(image, bytes):
                img_path = stem + ".jpg"
                with open(img_path, "wb") as fh:
                    fh.write(image)
            else:
                img_path = stem + ".png"
                lf.io.save_image(img_path, image.to("float32") / 255.0, include_provenance=False)
        st = Path(img_path).stat()
        self._closing = False
        self._closing_request = 0
        self._close_pending = False
        self.key = (lens, frame_idx)
        self.points = list(points)
        self.box = box
        self._shape = out_shape
        self.submitted_at = time.monotonic()
        self.phase = "queued"
        self.error = ""
        self.download_model = ""
        self.download_done = 0
        self.download_total = 0
        self.status_rev += 1
        self.mask = None
        self.scores = []
        self.semantic_limited = False
        fg_bg = [[float(x), float(y), 1.0 if pos else 0.0] for (x, y, pos) in points]
        box_arg = [float(box[0]), float(box[1]), float(box[2]), float(box[3])] if box is not None else None
        options = {"semantic": semantic} if semantic is not None else {}
        req = lf.ui.sam_preview_submit(
            path=img_path,
            revision=f"lens{lens}_f{frame_idx}_{int(st.st_mtime_ns)}",
            mtime_ns=int(st.st_mtime_ns),
            size_bytes=int(st.st_size),
            points=fg_bg,
            box=box_arg,
            **options,
        )
        self.request = int(req)
        self.phase = "running" if self.request else "closing"
        if not self.request:
            self._closing = True
        return self.request

    def poll(self) -> bool:
        if self._close_pending:
            try:
                self.close()
                if self._close_pending:
                    return False
                return False
            except Exception:
                return False
        if self._closing:
            try:
                res = lf.ui.sam_preview_poll()
            except Exception:
                return False
            phase = str((res or {}).get("phase", "idle")).lower() if res else "idle"
            if phase == "idle" or int((res or {}).get("request", 0)) != self._closing_request:
                self._closing = False
                self.phase = "idle"
            return False
        if not self.request or not self.busy:
            return False
        res = lf.ui.sam_preview_poll()
        if not res:
            return False
        if int(res.get("request", 0)) != self.request:
            self.request = 0
            self.phase = "idle"
            self.status_rev += 1
            return False
        phase = str(res.get("phase", ""))
        if phase in _SAM_BUSY_PHASES or phase == "idle":
            if phase in _SAM_BUSY_PHASES:
                dl_model = str(res.get("download_model") or "")
                dl_done = int(res.get("download_done", 0) or 0)
                dl_total = int(res.get("download_total", 0) or 0)
                if (phase, dl_model, dl_done, dl_total) != (
                    self.phase, self.download_model, self.download_done, self.download_total
                ):
                    self.phase = phase
                    self.download_model = dl_model
                    self.download_done = dl_done
                    self.download_total = dl_total
                    self.status_rev += 1
            return False
        self.download_model = ""
        self.download_done = 0
        self.download_total = 0
        self.status_rev += 1
        if phase == "ready":
            overlays = res.get("overlays") or []
            scores = [float(s) for s in (res.get("scores") or [])]
            best = 0
            if scores and len(scores) == len(overlays):
                best = max(range(len(scores)), key=lambda i: scores[i])
            overlay = overlays[best] if overlays and res.get("matched_objects") != 0 else None
            self.mask = overlay_to_masked(overlay, self._shape[0], self._shape[1]) if overlay is not None else None
            self.scores = sorted(scores, reverse=True)
            self.semantic_limited = bool(res.get("semantic_limited"))
            self.ready_ms = (time.monotonic() - self.submitted_at) * 1000.0
            self.phase = "ready"
            self.error = ""
            return True
        self.phase = "error"
        self.error = str(res.get("error") or phase or lf.ui.tr("capture.err_sam_failed"))
        return True

    def close(self) -> None:
        request = self.request
        if not request:
            return
        try:
            state = lf.ui.sam_preview_poll() or {}
            if int(state.get("request", 0)) == request:
                lf.ui.sam_preview_close()
                state = lf.ui.sam_preview_poll() or {}
                self._closing_request = int(state.get("request", 0))
                self._closing = state.get("phase", "idle") != "idle"
            else:
                self._closing = False
            self.request = 0
            self._close_pending = False
        except Exception:
            # Retry on the UI thread, checking that the request still belongs to this bridge.
            self._close_pending = True
            try:
                lf.ui.request_redraw()
            except Exception:
                pass
        self.download_model = ""
        self.download_done = 0
        self.download_total = 0
        self.status_rev += 1
        self.phase = "closing" if self._close_pending or self._closing else "idle"
