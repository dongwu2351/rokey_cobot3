#!/usr/bin/env python3
"""Small JSON command publisher for Streamlit manual controls."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import uuid


DEFAULT_M0609_COMMAND_FILE = Path("/tmp/m0609_pick_load_command.json")


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temp_path, path)


def make_command_id(prefix: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"{prefix}_{timestamp}_{suffix}"


def build_joint_payload(joints_deg: list[float], steps: int) -> dict:
    if len(joints_deg) != 6:
        raise ValueError("joint command requires exactly 6 joint values")

    return {
        "id": make_command_id("ui_joint"),
        "mode": "joint_control",
        "unit": "deg",
        "arm_joints_deg": [float(value) for value in joints_deg],
        "joint_steps": max(1, int(steps)),
        "source": "streamlit_manual_control",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def build_gripper_payload(width_mm: float) -> dict:
    width = float(width_mm)
    if not math.isfinite(width):
        raise ValueError("gripper width must be finite")
    if width < 0.0:
        raise ValueError("gripper width must be greater than or equal to 0 mm")

    return {
        "id": make_command_id("ui_gripper"),
        "mode": "gripper",
        "gripper_width_mm": width,
        "source": "streamlit_manual_control",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    joint = subparsers.add_parser("joint")
    joint.add_argument(
        "--joints-deg",
        nargs=6,
        type=float,
        required=True,
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
    )
    joint.add_argument("--steps", type=int, default=60)
    joint.add_argument(
        "--command-file",
        type=Path,
        default=Path(
            os.environ.get(
                "PICK_LOAD_COMMAND_FILE",
                str(DEFAULT_M0609_COMMAND_FILE),
            )
        ),
    )

    gripper = subparsers.add_parser("gripper")
    gripper.add_argument("--width-mm", type=float, required=True)
    gripper.add_argument(
        "--command-file",
        type=Path,
        default=Path(
            os.environ.get(
                "PICK_LOAD_COMMAND_FILE",
                str(DEFAULT_M0609_COMMAND_FILE),
            )
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == "joint":
        payload = build_joint_payload(args.joints_deg, args.steps)
        atomic_write_json(args.command_file, payload)
        print(
            json.dumps(
                {
                    "command_file": str(args.command_file),
                    "payload": payload,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.command == "gripper":
        payload = build_gripper_payload(args.width_mm)
        atomic_write_json(args.command_file, payload)
        print(
            json.dumps(
                {
                    "command_file": str(args.command_file),
                    "payload": payload,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    raise ValueError(f"unsupported command: {args.command}")


if __name__ == "__main__":
    main()
