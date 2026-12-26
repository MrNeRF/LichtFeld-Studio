from typing import TYPE_CHECKING
from .operators import Operator
import lichtfeld as lf

class OperatorContext:

    def __init__(self):
        ...

    def _get_app_context(self):
        ...

    @property
    def has_scene(self) -> bool:
        ...

    @property
    def has_selection(self) -> bool:
        ...

    @property
    def num_gaussians(self) -> int:
        ...

    @property
    def can_transform(self) -> bool:
        ...

    def modal_handler_add(self, operator: 'Operator'):
        ...

    def modal_handler_remove(self, operator: 'Operator'):
        ...

    def has_modal_handlers(self) -> bool:
        ...

    def get_modal_handlers(self) -> list['Operator']:
        ...

    def dispatch_modal_event(self, event) -> bool:
        ...
_context: OperatorContext = ...

def get_context() -> OperatorContext:
    ...

def reset_context():
    ...
