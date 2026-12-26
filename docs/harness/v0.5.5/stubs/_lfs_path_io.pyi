import builtins
import hashlib
import ntpath
import os
import pathlib
import sys
import tempfile as _tempfile

def logical_path(value):
    ...

def _dos_device_name(value):
    ...

def _needs_verbatim(value):
    ...

def native_path(value, *, force_extended=False):
    ...
Path = pathlib.Path

def open(file, *args, **kwargs):
    ...

def walk(top, *args, **kwargs):
    ...

class TemporaryDirectory(_tempfile.TemporaryDirectory):

    @classmethod
    def _rmtree(cls, name, *args, **kwargs):
        ...

def _component_units(name):
    ...

def _artifact_filename_key(source):
    ...

def bounded_sibling_path(source, suffix):
    ...

def temporary_prefix(source):
    ...

def executable_kwargs(command):
    ...
