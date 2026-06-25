"""Lightweight vision interface for future pick-position providers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class DetectedObject:
    """Object pose result that can feed the robot-arm pick position."""

    position: Sequence[float]
    frame: str = "world"
    label: str | None = None
    confidence: float | None = None


class VisionProvider:
    """Placeholder provider for future perception integration."""

    def get_detected_object(self) -> DetectedObject | None:
        """Return the latest detected object when vision is implemented."""
        return None
