import os
from concurrent.futures import ThreadPoolExecutor
from _lfs_path_io import native_path

class SourceChangedError(RuntimeError):
    ...

def _read(path, image_info, previous):
    ...

def _sample(path, expected, x, y, sampler):
    ...

class PreviewMetadata:

    def __init__(self):
        ...

    def reset(self):
        ...

    def tick(self, wanted, image_info, cached=None):
        ...

    def close(self):
        ...

    def sample(self, path, expected, x, y, sampler):
        ...
