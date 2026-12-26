import os
from typing import Optional

def value(name: str) -> Optional[str]:
    ...

def flag(name: str, default: bool=False) -> bool:
    ...
