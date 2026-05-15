from __future__ import annotations

from typing import NoReturn


class CalibridgeError(RuntimeError):
    """Expected user-facing CLI error."""


def fail(message: str) -> NoReturn:
    raise CalibridgeError(message)
