from __future__ import annotations
from typing import Any
import logging
import time
from collections.abc import Callable
from contextlib import contextmanager
from threading import Lock
from typing import Generic, TypeVar
T: Any
logger: Any

class Signal(Generic[T]):
    __slots__ = ...

    def __init__(self, initial_value: T, name: str='') -> None:
        ...

    @property
    def value(self) -> T:
        ...

    @value.setter
    def value(self, new_value: T) -> None:
        ...

    def _notify(self) -> None:
        ...

    def subscribe(self, callback: Callable[[T], None]) -> Callable[[], None]:
        ...

    def subscribe_as(self, owner: str, callback: Callable[[T], None]) -> Callable[[], None]:
        ...

    def peek(self) -> T:
        ...

    def __repr__(self) -> str:
        ...

class ComputedSignal(Generic[T]):
    __slots__ = ...

    def __init__(self, compute: Callable[[], T], dependencies: list[Signal]) -> None:
        ...

    def _on_dependency_change(self, _: object) -> None:
        ...

    @property
    def value(self) -> T:
        ...

    def _notify(self) -> None:
        ...

    def subscribe(self, callback: Callable[[T], None]) -> Callable[[], None]:
        ...

    def subscribe_as(self, owner: str, callback: Callable[[T], None]) -> Callable[[], None]:
        ...

    def __repr__(self) -> str:
        ...

class ThrottledSignal(Generic[T]):
    __slots__ = ...

    def __init__(self, initial_value: T, max_rate_hz: float=60.0, name: str='') -> None:
        ...

    @property
    def value(self) -> T:
        ...

    @value.setter
    def value(self, new_value: T) -> None:
        ...

    def flush(self) -> None:
        ...

    def subscribe(self, callback: Callable[[T], None]) -> Callable[[], None]:
        ...

    def subscribe_as(self, owner: str, callback: Callable[[T], None]) -> Callable[[], None]:
        ...

    def __repr__(self) -> str:
        ...

class _BatchContext:
    __slots__ = ...

    def __init__(self) -> None:
        ...

class Batch:

    def __enter__(self) -> Batch:
        ...

    def __exit__(self, *args: object) -> None:
        ...

@contextmanager
def batch():
    ...
