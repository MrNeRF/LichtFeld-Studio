from typing import Any
import hashlib
import json
import io
import uuid
import zlib
import stat
import struct
from zipfile import ZIP_STORED, ZipFile
from . import gallery_validation as codec
MAX_PROJECT_BYTES: Any
CHAPTERS = {b'PROJ', b'REFS', b'SCNG', b'PRMS', b'SELM', b'VIEW', b'GUIL', b'EDTR', b'SEQR', b'METR'}

def _check(value, message='Invalid portable LichtFeld project.'):
    ...

def _crc(data):
    ...

def _crc_table():
    ...

def read_project(source):
    ...

class SliceReader(io.RawIOBase):

    def __init__(self, source, offset, size):
        ...

    def readable(self):
        ...

    def seekable(self):
        ...

    def tell(self):
        ...

    def seek(self, offset, whence=0):
        ...

    def read(self, size=-1):
        ...

class ProjectFile:

    def __init__(self, source):
        ...

    def _copy(self, asset, output, metadata, progress, environment=False):
        ...

    def copy_node(self, index, output, *, progress=None):
        ...

    def copy_environment(self, output, *, progress=None):
        ...
NGSP_MAGIC = 1347635022
SPZ_COORDINATE_EXTENSION = 2914910211
SPZ_FLAG_ANTIALIASED = 1
SPZ_FLAG_HAS_EXTENSIONS = 2
SPZ_MAX_COORDINATE_SYSTEM = 16
SPZ_HEADER_SIZE = 32

def spz_stream_sizes(count, degree):
    ...

def validate_spz(stream, count):
    ...

def _validate_spz_extensions(stream, start, end):
    ...

def license_member(name):
    ...

def validate_compressed(stream, extension, count):
    ...
