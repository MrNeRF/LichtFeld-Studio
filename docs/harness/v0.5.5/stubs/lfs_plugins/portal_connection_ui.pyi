from _lfs_path_io import native_path
import os
import struct
import zlib
from _lfs_path_io import Path
from ._qrcodegen import QrCode

def connection_state(account, *, busy=False):
    ...

def connection_action(state):
    ...

def qr_image_path(payload, directory):
    ...
