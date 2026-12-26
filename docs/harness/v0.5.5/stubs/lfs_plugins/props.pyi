from typing import Any, Callable, Optional, Type, TypeVar, Iterator, List
import logging
T: Any
LOG: Any

class PropSubtype:
    NONE = ''
    FILE_PATH = 'FILE_PATH'
    DIR_PATH = 'DIR_PATH'
    FILE_NAME = 'FILE_NAME'
    COLOR = 'COLOR'
    COLOR_GAMMA = 'COLOR_GAMMA'
    TRANSLATION = 'TRANSLATION'
    DIRECTION = 'DIRECTION'
    VELOCITY = 'VELOCITY'
    ACCELERATION = 'ACCELERATION'
    XYZ = 'XYZ'
    EULER = 'EULER'
    QUATERNION = 'QUATERNION'
    AXISANGLE = 'AXISANGLE'
    ANGLE = 'ANGLE'
    FACTOR = 'FACTOR'
    PERCENTAGE = 'PERCENTAGE'
    TIME = 'TIME'
    DISTANCE = 'DISTANCE'
    POWER = 'POWER'
    TEMPERATURE = 'TEMPERATURE'
    PIXEL = 'PIXEL'
    UNSIGNED = 'UNSIGNED'
    LAYER = 'LAYER'
    LAYER_MEMBER = 'LAYER_MEMBER'

class Property:

    def __init__(self, default: Any=None, name: str='', description: str='', subtype: str='', update: Optional[Callable[['PropertyGroup', Any], None]]=None):
        ...

    def __set_name__(self, owner: type, name: str) -> None:
        ...

    def __get__(self, obj: Any, objtype: type=None) -> Any:
        ...

    def __set__(self, obj: Any, value: Any) -> None:
        ...

    def validate(self, value: Any) -> Any:
        ...

class FloatProperty(Property):

    def __init__(self, default: float=0.0, min: float=float('-inf'), max: float=float('inf'), step: float=0.1, precision: int=3, subtype: str='', **kw):
        ...

    def validate(self, value: Any) -> float:
        ...

class IntProperty(Property):

    def __init__(self, default: int=0, min: int=-2 ** 31, max: int=2 ** 31 - 1, step: int=1, **kw):
        ...

    def validate(self, value: Any) -> int:
        ...

class BoolProperty(Property):

    def __init__(self, default: bool=False, **kw):
        ...

    def validate(self, value: Any) -> bool:
        ...

class EnumProperty(Property):

    def __init__(self, items: Optional[list[tuple[str, str, str]]]=None, default: Optional[str]=None, **kw):
        ...

    def validate(self, value: Any) -> str:
        ...

class StringProperty(Property):

    def __init__(self, default: str='', maxlen: int=0, subtype: str='', **kw):
        ...

    def validate(self, value: Any) -> str:
        ...

class FloatVectorProperty(Property):

    def __init__(self, default: tuple=(0.0, 0.0, 0.0), size: int=3, min: float=float('-inf'), max: float=float('inf'), subtype: str='', **kw):
        ...

    def validate(self, value: Any) -> tuple:
        ...

class IntVectorProperty(Property):

    def __init__(self, default: tuple=(0, 0, 0), size: int=3, min: int=-2 ** 31, max: int=2 ** 31 - 1, **kw):
        ...

    def validate(self, value: Any) -> tuple:
        ...

class PropertyGroup:
    _property_values: dict
    _runtime_properties: dict
    _instances: dict = ...
    _value_cache: dict = ...
    _runtime_cache: dict = ...

    def __init_subclass__(cls, **kwargs):
        ...

    def __init__(self) -> None:
        ...

    @classmethod
    def get_instance(cls: Type[T]) -> T:
        ...

    def _save_values(self) -> None:
        ...

    def _restore_values(self) -> None:
        ...

    @classmethod
    def clear_cache(cls, class_name: str='') -> None:
        ...

    def _init_properties(self) -> None:
        ...

    @classmethod
    def _get_property_descriptors(cls) -> dict[str, Property]:
        ...

    def add_property(self, name: str, prop: Property) -> None:
        ...

    def remove_property(self, name: str) -> None:
        ...

    def get_all_properties(self) -> dict[str, Property]:
        ...

    def __getattr__(self, name: str) -> Any:
        ...

    def __setattr__(self, name: str, value: Any) -> None:
        ...

    def get(self, prop_id: str) -> Any:
        ...

    def set(self, prop_id: str, value: Any) -> None:
        ...

class CollectionProperty(Property):

    def __init__(self, type: Type[T], **kw) -> None:
        ...

    def add(self) -> T:
        ...

    def remove(self, index: int) -> None:
        ...

    def clear(self) -> None:
        ...

    def move(self, from_idx: int, to_idx: int) -> None:
        ...

    def __iter__(self) -> Iterator[T]:
        ...

    def __len__(self) -> int:
        ...

    def __getitem__(self, index: int) -> T:
        ...

    def validate(self, value: Any) -> List[T]:
        ...

class PointerProperty(Property):

    def __init__(self, type: Type[T], **kw) -> None:
        ...

    def get_instance(self) -> T:
        ...

    def validate(self, value: Any) -> Any:
        ...

class TensorProperty(Property):

    def __init__(self, shape: tuple=(), dtype: str='float32', device: str='cuda', **kw) -> None:
        ...

    def validate(self, value: Any) -> Any:
        ...
