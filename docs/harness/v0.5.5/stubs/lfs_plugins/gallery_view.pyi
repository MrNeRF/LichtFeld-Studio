from __future__ import annotations
import copy
import math
TONEMAPPING = ('none', 'linear', 'filmic', 'hejl', 'aces', 'aces2', 'neutral')

def viewer_vector(value):
    ...

def capture_camera_path(lf):
    ...

def restore_camera_path(lf, path):
    ...

def capture_view(lf):
    ...

def restore_view(lf, view, *, environment_path=None):
    ...
