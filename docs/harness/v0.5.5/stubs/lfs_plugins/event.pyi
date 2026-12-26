import lichtfeld.ui as ui

class Event:
    TYPE_MOUSE_BUTTON = ...
    TYPE_MOUSE_MOVE = ...
    TYPE_SCROLL = ...
    TYPE_KEY = ...

    def __init__(self, raw_event):
        ...

    @property
    def type_str(self) -> str:
        ...

    @property
    def value_str(self) -> str:
        ...

    @property
    def is_mouse_button(self) -> bool:
        ...

    @property
    def is_mouse_move(self) -> bool:
        ...

    @property
    def is_scroll(self) -> bool:
        ...

    @property
    def is_key(self) -> bool:
        ...

    @property
    def mouse_x(self) -> float:
        ...

    @property
    def mouse_y(self) -> float:
        ...

    @property
    def delta_x(self) -> float:
        ...

    @property
    def delta_y(self) -> float:
        ...

    @property
    def scroll_x(self) -> float:
        ...

    @property
    def scroll_y(self) -> float:
        ...

    @property
    def button(self) -> int:
        ...

    @property
    def key(self) -> int:
        ...

    @property
    def action(self) -> int:
        ...

    @property
    def mods(self) -> int:
        ...

    @property
    def shift(self) -> bool:
        ...

    @property
    def ctrl(self) -> bool:
        ...

    @property
    def alt(self) -> bool:
        ...

    @property
    def over_gui(self) -> bool:
        ...
_last_event: Event = ...

def set_last_event(event: Event):
    ...

def get_last_event() -> Event:
    ...
