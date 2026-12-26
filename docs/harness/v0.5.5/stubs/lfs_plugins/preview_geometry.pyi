from math import ceil, floor
THUMB_ROW_DP = 64.0
THUMB_OVERSCAN = 4
FILMSTRIP_WIDTH_DP = 96.0
FILMSTRIP_MAX_WIDTH_DP = 320.0

def clamp_filmstrip_width(width):
    ...

def thumbnail_row_dp(filmstrip_width=FILMSTRIP_WIDTH_DP):
    ...

def visible_thumbnail_range(count, scroll_top, viewport_height, dp_ratio=1.0, row_dp=THUMB_ROW_DP):
    ...

def view_to_source(layout, rotation, x, y):
    ...

def source_to_view(layout, rotation, x, y):
    ...
