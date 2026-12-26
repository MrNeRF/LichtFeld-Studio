from dataclasses import dataclass
from _lfs_path_io import Path
import os

@dataclass(frozen=True)
class ProjectPathIdentity:
    path: Path
    canonical_path: Path
    identity: tuple | None

    @classmethod
    def capture(cls, path):
        ...

    def validate(self):
        ...
