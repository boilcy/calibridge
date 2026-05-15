from __future__ import annotations

from typing import NoReturn


class CalibrsError(RuntimeError):
    """Expected user-facing CLI error."""


def fail(message: str) -> NoReturn:
    raise CalibrsError(message)
