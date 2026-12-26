from __future__ import annotations
from typing import Any
import logging
from collections import defaultdict
from threading import Lock
from typing import Callable
logger: Any

class SubscriptionRegistry:
    _instance: SubscriptionRegistry | None = ...

    def __init__(self) -> None:
        ...

    @classmethod
    def instance(cls) -> SubscriptionRegistry:
        ...

    def register(self, owner: str, unsubscribe: Callable[[], None]) -> Callable[[], None]:
        ...

    def unsubscribe_all(self, owner: str) -> int:
        ...
