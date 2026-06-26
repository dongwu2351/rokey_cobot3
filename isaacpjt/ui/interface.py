"""Lightweight UI-facing task input interface.

This module intentionally does not implement a concrete UI yet. It defines the
shape that a future UI can return to the top-level main module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class UiTaskInput:
    """Values collected from a future UI before building a task request."""

    goal: Sequence[float] | None = None
    pick: Sequence[float] | None = None
    drop: Sequence[float] | None = None
    align_yaw_deg: float | None = None
    fine_distance_m: float | None = None
    frame: str = "world"


class UiInputProvider:
    """Placeholder provider for future UI integration."""

    def get_task_input(self) -> UiTaskInput | None:
        """Return a UI task input when a UI exists.

        Returning None means the caller should keep using CLI/default values.
        """
        return None


