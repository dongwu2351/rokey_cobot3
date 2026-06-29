"""Gripper width calibration helpers for M0609 pick/load commands."""

from __future__ import annotations

import math
from typing import Mapping


DEFAULT_CONTACT_MARGIN_M = 0.004


def contact_margin_from_env(
    env: Mapping[str, str],
    default_m: float = DEFAULT_CONTACT_MARGIN_M,
) -> float:
    """Read the width over-close/contact margin from environment variables."""
    for key in ("GRIPPER_CONTACT_MARGIN_M", "GRIPPER_OVERCLOSE_MARGIN_M"):
        raw = env.get(key)
        if raw not in (None, ""):
            value = float(raw)
            if not math.isfinite(value):
                raise RuntimeError(f"{key} must be finite. got={raw!r}")
            return max(0.0, value)

    for key in ("GRIPPER_CONTACT_MARGIN_MM", "GRIPPER_OVERCLOSE_MARGIN_MM"):
        raw = env.get(key)
        if raw not in (None, ""):
            value_mm = float(raw)
            if not math.isfinite(value_mm):
                raise RuntimeError(f"{key} must be finite. got={raw!r}")
            return max(0.0, value_mm / 1000.0)

    return max(0.0, float(default_m))


def effective_gripper_width_m(
    requested_width_m: float,
    open_width_m: float,
    contact_margin_m: float,
) -> float:
    """Return the physical target gap after applying the over-close margin."""
    requested = float(requested_width_m)
    if not math.isfinite(requested):
        raise RuntimeError(f"gripper width must be finite. got={requested_width_m!r}")

    max_width = max(1.0e-6, float(open_width_m))
    margin = max(0.0, float(contact_margin_m))
    return min(max(requested - margin, 0.0), max_width)


def width_to_close_joint(
    requested_width_m: float,
    *,
    open_width_m: float,
    open_joint: float,
    close_at_zero_width: float,
    close_min: float,
    close_max: float,
    contact_margin_m: float,
    close_at_max_width: float | None = None,
) -> float:
    """Convert a requested finger gap to a simulated close joint target."""
    effective_width = effective_gripper_width_m(
        requested_width_m,
        open_width_m=open_width_m,
        contact_margin_m=contact_margin_m,
    )
    max_width = max(1.0e-6, float(open_width_m))
    ratio_closed = 1.0 - effective_width / max_width
    wide_object_joint = (
        float(open_joint)
        if close_at_max_width is None
        else float(close_at_max_width)
    )
    value = wide_object_joint + ratio_closed * (
        float(close_at_zero_width) - wide_object_joint
    )
    return min(max(value, float(close_min)), float(close_max))
