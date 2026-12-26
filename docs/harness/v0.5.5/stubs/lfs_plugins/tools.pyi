from typing import Optional
from .tool_defs.builtin import BUILTIN_TOOLS, get_tool_by_id
from .tool_defs.definition import ToolDef

class ToolRegistry:
    _active_tool_id: str = ...
    _custom_tools: dict[str, ToolDef] = ...

    @classmethod
    def register_tool(cls, tool: ToolDef) -> None:
        ...

    @classmethod
    def unregister_tool(cls, tool_id: str) -> None:
        ...

    @classmethod
    def get(cls, tool_id: str) -> Optional[ToolDef]:
        ...

    @classmethod
    def get_all(cls) -> list[ToolDef]:
        ...

    @classmethod
    def set_active(cls, tool_id: str) -> bool:
        ...

    @classmethod
    def clear_active(cls):
        ...

    @classmethod
    def get_active(cls) -> Optional[ToolDef]:
        ...

    @classmethod
    def get_active_id(cls) -> str:
        ...

    @classmethod
    def sync_native_active(cls) -> None:
        ...

    @classmethod
    def clear(cls):
        ...

def register():
    ...

def unregister():
    ...
