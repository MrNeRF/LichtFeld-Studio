from dataclasses import dataclass, field

@dataclass
class MaskDraft:
    revision: str
    points: list = ...
    box: tuple | None = ...

@dataclass(frozen=True)
class MaskApply:
    request: int
    proposal_request: int
    camera_uuid: str | None
    key: tuple
    kind: str = ...
PERSON_DESCRIPTION = 'person'
DEFAULT_SEMANTIC_CONFIDENCE_PCT = 40

class FrameMaskEditor:
    DEFAULT_SEMANTIC_CONFIDENCE = ...
    BUSY_PHASES = ...

    def __init__(self, on_edit=None):
        ...

    @property
    def draft(self):
        ...

    @property
    def busy(self):
        ...

    def invalidate(self, keep_refinement=False):
        ...

    @property
    def dragging(self):
        ...

    def dragged_box(self, point):
        ...

    @property
    def signature(self):
        ...

    @property
    def can_refine(self):
        ...

    def bind(self, path, revision):
        ...

    def point(self, x, y, label):
        ...

    def remove_selected(self):
        ...

    def move_selected(self, x, y):
        ...

    def flip_selected(self):
        ...

    def set_box(self, start, end):
        ...

    def _edited(self, before):
        ...

    def restore(self, key, state):
        ...

    def clear(self):
        ...

    def accept(self, snapshot):
        ...

    @property
    def overlay(self):
        ...
