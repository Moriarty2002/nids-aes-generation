"""Progress callback shared by training, evaluation, and orchestration."""

from __future__ import annotations

from typing import Any, Protocol


class ProgressCallback(Protocol):
    """Optional stage/completed-unit notification, with no model access."""

    def __call__(self, phase: str, *, completed: int | None = None,
                 total: int | None = None, unit: str | None = None,
                 status: str = 'running', **details: Any) -> None: ...
