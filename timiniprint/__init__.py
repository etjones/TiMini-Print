"""TiMini Print Bluetooth printer toolkit."""
from __future__ import annotations

import importlib
from typing import Any, List

__version__ = "0.9.1"

# Names re-exported lazily from ``timiniprint.simple``, so importing a single
# subpackage does not load the Bluetooth stack.
_SIMPLE_EXPORTS = (
    "DocumentReadError",
    "PrintSettings",
    "Printer",
    "PrinterConnectionError",
    "PrinterError",
    "PrinterNotFoundError",
    "PrinterNotReadyError",
    "UnsupportedDocumentError",
    "find_printer",
)

__all__ = ["__version__", *_SIMPLE_EXPORTS]


def __getattr__(name: str) -> Any:
    if name in _SIMPLE_EXPORTS:
        return getattr(importlib.import_module(".simple", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(_SIMPLE_EXPORTS))
