from typing import Any
import math
import os
import stat
import struct
MAX_NODES = 4096
MAX_MANIFEST_BYTES: Any
MAX_HEADER_BYTES: Any
MAX_READ_BYTES: Any
CHUNK_BYTES: Any
MAX_ENVIRONMENT_PIXELS = 8388608

def environment_header(source, size):
    ...

def _environment_values(chunk):
    ...

def _require(condition, message):
    ...

def _object(pairs):
    ...

def _constant(value):
    ...

def _matrix(value):
    ...

def _degree(value):
    ...

def _properties(degree):
    ...

def _ply_header(source, size):
    ...

def _stamp(source):
    ...
