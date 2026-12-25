# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Source-pixel geometry shared by preview gestures and color sampling."""

from math import ceil, floor


THUMB_ROW_DP = 64.0
THUMB_OVERSCAN = 4

FILMSTRIP_WIDTH_DP = 96.0
FILMSTRIP_MAX_WIDTH_DP = 320.0
# Filmstrip padding (2 x 6dp) plus its 1dp border, and the row space around a thumbnail.
_FILMSTRIP_CHROME_DP = 13.0
_THUMB_ROW_GAP_DP = 10.0
_THUMB_ASPECT = (THUMB_ROW_DP - _THUMB_ROW_GAP_DP) / (FILMSTRIP_WIDTH_DP - _FILMSTRIP_CHROME_DP)


def clamp_filmstrip_width(width):
    return min(FILMSTRIP_MAX_WIDTH_DP, max(FILMSTRIP_WIDTH_DP, float(width)))


def thumbnail_row_dp(filmstrip_width=FILMSTRIP_WIDTH_DP):
    """Row height that keeps the default thumbnail aspect as the filmstrip widens."""
    inner = clamp_filmstrip_width(filmstrip_width) - _FILMSTRIP_CHROME_DP
    return round(inner * _THUMB_ASPECT + _THUMB_ROW_GAP_DP, 1)


def visible_thumbnail_range(count, scroll_top, viewport_height, dp_ratio=1.0, row_dp=THUMB_ROW_DP):
    """Rml scroll offsets are physical pixels; spacers are authored in dp."""
    top = max(0.0, scroll_top / dp_ratio)
    height = max(row_dp, viewport_height / dp_ratio)
    first = min(count, max(0, floor(top / row_dp) - THUMB_OVERSCAN))
    last = min(count, ceil((top + height) / row_dp) + THUMB_OVERSCAN)
    return first, max(first, last)


def view_to_source(layout, rotation, x, y):
    """Map viewport-local dp to continuous source coordinates (before rounding)."""
    dx = x - layout["offset_x"] - layout["draw_width"] * 0.5
    dy = y - layout["offset_y"] - layout["draw_height"] * 0.5
    ux, uy = ((dx, dy), (dy, -dx), (-dx, -dy), (-dy, dx))[rotation % 4]
    return (ux / layout["scale"] + layout["width"] * 0.5,
            uy / layout["scale"] + layout["height"] * 0.5)


def source_to_view(layout, rotation, x, y):
    dx = (x - layout["width"] * 0.5) * layout["scale"]
    dy = (y - layout["height"] * 0.5) * layout["scale"]
    rx, ry = ((dx, dy), (-dy, dx), (-dx, -dy), (dy, -dx))[rotation % 4]
    return (rx + layout["offset_x"] + layout["draw_width"] * 0.5,
            ry + layout["offset_y"] + layout["draw_height"] * 0.5)
