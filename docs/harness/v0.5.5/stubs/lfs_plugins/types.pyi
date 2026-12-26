from typing import Set
from .props import PropertyGroup
import lichtfeld as _lf
Panel = _lf.ui.Panel

class Event:
    type: str
    value: str
    mouse_x: float
    mouse_y: float
    mouse_region_x: float
    mouse_region_y: float
    delta_x: float
    delta_y: float
    scroll_x: float
    scroll_y: float
    shift: bool
    ctrl: bool
    alt: bool
    pressure: float
    over_gui: bool
    key_code: int

class Operator(PropertyGroup):
    label: str = ...
    description: str = ...
    options: Set[str] = ...

    @classmethod
    def _class_id(cls) -> str:
        ...

    @classmethod
    def poll(cls, context) -> bool:
        ...

    def invoke(self, context, event: Event) -> set:
        ...

    def execute(self, context) -> set:
        ...

    def modal(self, context, event: Event) -> set:
        ...

    def cancel(self, context):
        ...

class Menu:
    label: str = ...
    location: str = ...
    order: int = ...

    def menu_items(self):
        ...

    def draw(self, layout):
        ...
