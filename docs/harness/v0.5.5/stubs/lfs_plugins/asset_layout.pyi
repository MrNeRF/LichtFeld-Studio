import math
RESULTS_MIN_HEIGHT = 160.0
SIDEBAR_PADDING = 16.0
GALLERY_SECTION_HEIGHT = 140.0
LOCAL_SECTION_HEIGHT = 77.0
FOLDER_ROW_HEIGHT = 34.0
RESIZE_HANDLES_HEIGHT = 20.0
GALLERY_CARD_GAP = 10.0
GALLERY_CARD_PREFERRED_WIDTH = 208.0
GALLERY_HORIZONTAL_CHROME = 48.0
BREAKPOINT_COMPACT_MAX = 360.0
BREAKPOINT_NARROW_MAX = 680.0
BREAKPOINT_MEDIUM_MAX = 1000.0
GRID_GAP = 12.0
GRID_HORIZONTAL_PADDING = 24.0
LIST_ACTION_COLUMN_WIDTH = 32.0
THUMBNAIL_MIN = 112.0
THUMBNAIL_MAX = 320.0
INSPECTOR_COLUMN_MIN = 320.0
THUMBNAIL_DEFAULTS = {'compact': 112.0, 'narrow': 136.0, 'medium': 168.0, 'wide': 168.0}

def breakpoint_for_width(width):
    ...

def grid_columns(width, card_width, gap=GRID_GAP, horizontal_padding=GRID_HORIZONTAL_PADDING):
    ...

def grid_slot_width(width, card_width, gap=GRID_GAP, horizontal_padding=GRID_HORIZONTAL_PADDING):
    ...

def card_geometry(card_width):
    ...

def breakpoint_metrics(width):
    ...

def native_to_dp(value, scale):
    ...

def gallery_columns(width, *, preferred=GALLERY_CARD_PREFERRED_WIDTH, horizontal_chrome=GALLERY_HORIZONTAL_CHROME, gap=GALLERY_CARD_GAP):
    ...

def gallery_slot_width(width, *, preferred=GALLERY_CARD_PREFERRED_WIDTH, horizontal_chrome=GALLERY_HORIZONTAL_CHROME, gap=GALLERY_CARD_GAP):
    ...

def panel_layout(height, *, folder_count=0, folders_collapsed=False, info_height=220.0, toolbar_height=115.0, results_header_height=49.0, sidebar_content_height=None):
    ...

def list_columns(width, measured=None, overrides=None):
    ...

def list_column_widths(width, overrides=None, measured=None):
    ...
