"""numpy, imported on first use so `import cutmaster_ai` stays light (the [qc] extra is optional)."""

from __future__ import annotations

import importlib
import importlib.util


def numpy_available() -> bool:
    return importlib.util.find_spec("numpy") is not None


class _LazyNumpy:
    def __getattr__(self, name: str):
        return getattr(importlib.import_module("numpy"), name)


np = _LazyNumpy()
