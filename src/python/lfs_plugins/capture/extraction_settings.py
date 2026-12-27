# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Settings and validation for Frame Extractor jobs."""

import math

import lichtfeld as lf

from ..localization import normalize_decimal_text, normalize_integer_text


DEFAULTS = dict(mode="fps", sequence_mode="all", fps="1", interval="1", format="png", quality="95",
                size="original", scale="50", width="1920", height="1080", rotation="0",
                metadata=False, tonemap=True, preset="2", pattern="frame_%05d", first="1",
                sharp=False, algorithm="combined", strategy="threshold", threshold="10", candidates="10",
                mask=False, dilation="12", required=False, model="", circle=False, recenter=False,
                fov="190", view="120", manual=False, x="0.5", y="0.5", seed="0", output="")


def validated_format(settings, labels):
    values = settings.copy()
    try:
        values["quality"] = int(normalize_integer_text(values["quality"])) if values["format"] == "jpg" else int(DEFAULTS["quality"])
    except (ValueError, OverflowError):
        raise ValueError(labels["quality_label"]) from None
    if not 1 <= values["quality"] <= 100:
        raise ValueError(labels["quality_label"])
    return values


def numeric_setting(key, raw, label):
    try:
        if key in ("fps", "threshold", "fov", "view", "x", "y"):
            value = float(normalize_decimal_text(raw))
        else:
            value = int(normalize_integer_text(raw))
    except (ValueError, OverflowError):
        raise ValueError(label) from None
    if not math.isfinite(value) or abs(value) > 2147483647:
        raise ValueError(label)
    return value


def apply_sequence_sampling(selection, settings, labels):
    mode = settings.get("sequence_mode", "all")
    if mode == "all":
        return
    value = numeric_setting(mode, settings[mode], labels[mode])
    if value <= 0:
        raise ValueError(labels[mode])
    modes = lf.capture.CaptureDensityMode
    selection.clip_density = []
    selection.clip_density_param = []
    if mode == "fps":
        selection.density = modes.FPS
        selection.target_fps = value
    else:
        selection.density = modes.EVERY_NTH
        selection.every_n = value


def validated(settings, labels):
    values = validated_format(settings, labels)
    active = dict(quality=values["format"] == "jpg", fps=values["mode"] == "fps",
                  interval=values["mode"] == "interval", scale=values["size"] == "scale",
                  width=values["size"] == "custom", height=values["size"] == "custom",
                  candidates=values["sharp"] and values["strategy"] == "window",
                  threshold=values["sharp"] and values["strategy"] == "threshold",
                  dilation=values["mask"], fov=values["mask"] and values["circle"],
                  view=values["mask"] and values["circle"] and values["recenter"],
                  x=values["mask"] and values["manual"], y=values["mask"] and values["manual"],
                  seed=values["mask"] and values["manual"])
    for key in ("quality", "interval", "scale", "width", "height", "rotation", "first",
                "candidates", "dilation", "seed", "fps", "threshold", "fov", "view", "x", "y"):
        raw = values[key] if active.get(key, True) else DEFAULTS[key]
        values[key] = numeric_setting(key, raw, labels[key])
    if values["scale"] <= 0:
        raise ValueError(labels["scale"])
    if values["rotation"] not in (0, 90, 180, 270):
        raise ValueError(labels["rotation"])
    if values["candidates"] < -1:
        raise ValueError(labels["candidates"])
    if not (1 <= values["quality"] <= 100 and values["fps"] > 0 and values["interval"] > 0
            and min(values["width"], values["height"]) > 0 and values["first"] >= 0
            and 0 <= values["threshold"] <= 100):
        raise ValueError(labels["settings"])
    values["preset"] = int(values["preset"])
    return values


def next_output(dest, reserved, *, avoid_existing=False):
    candidate = dest
    number = 2
    while candidate in reserved or (avoid_existing and candidate.exists()):
        candidate = dest.with_name(f"{dest.name}_{number}")
        number += 1
    reserved.add(candidate)
    return candidate


def queued_source_info(source):
    ordinary = source.kind == "video" and source.lens_count == 1 and len(source.video_paths) == 1
    clips = source.clips() if ordinary else ()
    hdr = bool(clips) and str(clips[0].get("color", "")).upper() == "HDR"
    return ordinary, hdr
