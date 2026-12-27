# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture speed formatting and viewport fit with the lightweight UI fixture."""

import importlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_capture_multi_video_and_hud import LOCALES, capture_modules  # noqa: F401


@pytest.fixture
def telemetry(capture_modules):
    strings = json.loads((LOCALES / "en.json").read_text(encoding="utf-8"))
    capture_modules.lf.ui.tr = lambda key: strings[key.split(".")[0]][key.split(".")[1]]
    return importlib.import_module(f"{capture_modules.controller.__package__}.telemetry")


def test_rate_uses_measured_coverage_and_preserves_pair_units(telemetry):
    snap = {"throughput": dict(fps=28, source_fps=30, realtime_factor=2.8, rate_unit="pairs",
                               rate_instant=29, active_elapsed_sec=42.9, stage_eta_sec=77.1)}
    summary = telemetry.format_telemetry(snap, "running")
    assert summary.hud_rate == "28.0 FPS · 2.8×"
    assert summary.slam_rate == "28.0 pairs/s · 2.8×"
    assert summary.slam_rate_hint == "Now 29.0 pairs/s"
    assert summary.slam_timing == "Elapsed 0:42 · Stage ETA 1:18"


@pytest.mark.parametrize("missing", [None, 0, -1, float("nan"), float("inf"), "bad"])
def test_invalid_telemetry_and_legacy_controller(telemetry, missing):
    snap = dict(fps=missing, realtime_factor=missing, stage_eta_sec=missing, active_elapsed_sec=missing)
    summary = telemetry.format_telemetry(snap, "starting")
    assert summary.hud_rate == "-- FPS · --"
    assert summary.slam_timing == "Elapsed --:-- · Stage ETA --:--"
    assert telemetry.summary_for(SimpleNamespace()) == telemetry.TelemetrySummary()
    assert telemetry.format_telemetry({}, "done").slam_summary == ""


def test_pause_finish_and_terminal_summary(telemetry):
    snap = dict(fps=84, realtime_factor=2.8, active_elapsed_sec=102.4, stage_eta_sec=0.2,
                avg_realtime_factor=2.1)
    assert telemetry.format_telemetry(snap, "running").slam_timing.endswith("0:01")
    paused = telemetry.format_telemetry(dict(snap, paused=True), "running")
    assert not paused.slam_rate and paused.slam_timing == "Elapsed 1:42"
    assert telemetry.format_telemetry(snap, "finishing").hud_rate == "1:42"
    done = telemetry.format_telemetry(snap, "done")
    assert done.hud_rate == done.slam_summary == "Total 1:42 · Avg 2.1×"
    assert not done.slam_timing and not done.slam_rate
    for phase in ("ready", "stopped", "error"):
        assert telemetry.format_telemetry(snap, phase) == telemetry.TelemetrySummary()


def test_localized_depth_rate_and_cache_refresh(telemetry):
    snap = dict(fps=12, rate_unit="views", active_elapsed_sec=3661, stage_eta_sec=3)
    assert telemetry.format_telemetry(snap, "finishing").slam_rate == "12.0 views/s"
    strings = json.loads((LOCALES / "de.json").read_text(encoding="utf-8"))
    telemetry.lf.ui.get_current_language = lambda: "de"
    telemetry.lf.ui.tr = lambda key: strings["capture"][key.split(".")[1]]
    summary = telemetry.format_telemetry(snap, "finishing")
    assert summary.slam_rate == "12.0 Ansichten/s"
    assert summary.slam_timing == "Vergangen 1:01:01 · Restzeit der Phase 0:03"


def test_mask_rate_keeps_lens_transition_and_resets_on_clip_change(telemetry):
    mask = telemetry.MaskTiming()
    status = dict(running=True, clip_index=0, phase="tracking", completed=0, total=100, wall_seconds=2)
    ctrl = SimpleNamespace(operator_mask_status=status)
    assert mask.text(ctrl) == "Elapsed 0:02 · Stage ETA --:--"
    status.update(lens=1, completed=60, wall_seconds=5)
    assert mask.text(ctrl) == "20.0 lens frames/s · Elapsed 0:05 · Stage ETA 0:02"
    status.update(clip_index=1, wall_seconds=6)
    assert mask.text(ctrl) == "Elapsed 0:06 · Stage ETA --:--"
    status.update(done=True)
    assert not mask.text(ctrl)


@pytest.mark.parametrize(("width", "expected"), [
    (500, "Capture   84.0 FPS · 2.8×"),
    (250, "Capture   2.8×"),
    (180, "Capture"),
])
def test_hud_badge_fit(telemetry, capture_modules, monkeypatch, width, expected):
    panel = capture_modules.hud.CaptureHudOverlay()
    ctrl = SimpleNamespace(capture_path="clip", handoff_phase="ready", slam_phase="running",
                           snap=dict(fps=84, realtime_factor=2.8), source_kind="video",
                           timeline_is_visible=lambda: True,
                           palette=lambda: dict.fromkeys(("border", "primary", "text", "text_dim"), (1, 1, 1)))
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)
    monkeypatch.setattr(panel, "_lines", lambda _: ("", ""))
    ui = Mock()
    ui.get_viewport_pos.return_value = (0, 0)
    ui.get_viewport_size.return_value = (width, 160)
    ui.calc_text_size.side_effect = lambda text: (10 * len(text), 16)
    panel.draw(ui)
    assert ui.draw_text.call_args.args[2] == expected


def test_rail_bindings_follow_session(telemetry, capture_modules, monkeypatch):
    ctrl = capture_modules.controller.CaptureController()
    monkeypatch.setattr(capture_modules.controller, "get", lambda: ctrl)
    model = Mock()
    bindings = {}
    model.bind_func.side_effect = bindings.__setitem__
    capture_modules.rail.CaptureRailPanel().on_bind_model(SimpleNamespace(create_data_model=lambda _: model))
    assert not bindings["slam_rate"]()
    ctrl.slam_phase = "running"
    ctrl.snap = dict(fps=84, realtime_factor=2.8, active_elapsed_sec=102, avg_realtime_factor=2.1)
    assert bindings["slam_rate"]() == "84.0 FPS · 2.8×"
    ctrl.slam_phase = "done"
    assert bindings["slam_summary"]() == "Total 1:42 · Avg 2.1×"


def test_rail_mount_installs_each_readout_once(capture_modules):
    anchors = {name: Mock() for name in (".cs-truth", ".cs-follow-pill", ".cs-result-dim")}
    doc = Mock()
    doc.query_selector.side_effect = anchors.get
    panel = capture_modules.rail.CaptureRailPanel()
    panel._mount_telemetry(doc)
    anchors['[data-attr-title="slam_timing"]'] = Mock()
    panel._mount_telemetry(doc)
    for selector, fields in (
        (".cs-truth", ("mask_timing",)),
        (".cs-follow-pill", ("slam_rate", "slam_timing", "slam_summary")),
        (".cs-result-dim", ("slam_summary",)),
    ):
        anchor = anchors[selector]
        insert = anchor.parent.return_value.insert_before
        insert.assert_called_once_with("div", anchor)
        markup = insert.return_value.set_inner_rml.call_args.args[0]
        for field in fields:
            assert "{{" + field + "}}" in markup
