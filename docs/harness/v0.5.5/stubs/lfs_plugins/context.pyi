import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

@dataclass
class SceneContext:
    scene: Any

    def set_selection_mask(self, mask: Any) -> None:
        ...

@dataclass
class ViewContext:
    image: Any
    screen_positions: Optional[Any]
    width: int
    height: int
    fov: float
    rotation: Any
    translation: Any

class CapabilityBroker:
    _local = ...

    def __init__(self, registry: 'CapabilityRegistry'):
        ...

    def invoke(self, name: str, args: Optional[Dict[str, Any]]=None) -> Dict[str, Any]:
        ...

    def has(self, name: str) -> bool:
        ...

    def list_all(self) -> List[str]:
        ...

@dataclass
class PluginContext:
    scene: Optional[SceneContext]
    view: Optional[ViewContext]
    capabilities: CapabilityBroker

    @classmethod
    def build(cls, registry: 'CapabilityRegistry', include_view: bool=True) -> 'PluginContext':
        ...
from .capabilities import CapabilityRegistry
