#!/usr/bin/env python3
"""ROS2 <-> Isaac Sim JSON-file bridge for M0609 commands.

This bridge intentionally accepts multiple command modes:
  - coord_only / pick_load: requires start and end vectors
  - get_joints / joint_control: does NOT require start/end
  - gripper_only: does NOT require start/end

It writes the normalized JSON payload to PICK_LOAD_COMMAND_FILE so the Isaac Sim
process can poll and execute it.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


NO_START_END_MODES = {
    "get_joints", "query_joints", "read_joints", "joint_status",
    "joint_control", "joint", "joints", "set_joint", "set_joints",
    "arm_joint", "arm_joints", "arm_joint_control", "joint_only",
    "gripper_only", "set_gripper", "gripper",
}

COORD_MODES = {
    "coord_only", "pick_load", "pick_place", "coordinate", "coordinate_only",
    "world_pick", "world_pick_load",
}


class M0609PickLoadFileBridge(Node):
    def __init__(self) -> None:
        super().__init__(os.environ.get("ROS_BRIDGE_NODE_NAME", "m0609_pick_load_file_bridge"))

        self.command_topic = os.environ.get("ROS_COMMAND_TOPIC", "/m0609/pick_load_command")
        self.status_topic = os.environ.get("ROS_STATUS_TOPIC", "/m0609/pick_load_status")
        self.command_file = Path(os.environ.get("PICK_LOAD_COMMAND_FILE", "/tmp/m0609_pick_load_command.json"))
        self.status_file = Path(os.environ.get("PICK_LOAD_STATUS_FILE", "/tmp/m0609_pick_load_status.json"))
        self._last_status_stamp: tuple[int, int] | None = None

        self.command_file.parent.mkdir(parents=True, exist_ok=True)
        self.status_file.parent.mkdir(parents=True, exist_ok=True)

        self._sub = self.create_subscription(String, self.command_topic, self._on_command, 10)
        self._status_pub = self.create_publisher(String, self.status_topic, 10)
        self._timer = self.create_timer(0.20, self._publish_status_from_file)

        self.get_logger().info(f"subscribing command topic: {self.command_topic}")
        self.get_logger().info(f"publishing status topic   : {self.status_topic}")
        self.get_logger().info(f"command file              : {self.command_file}")
        self.get_logger().info(f"status file               : {self.status_file}")

    @staticmethod
    def _validate_vector(data: dict[str, Any], key_candidates: tuple[str, ...], label: str) -> None:
        value = None
        for key in key_candidates:
            if key in data:
                value = data[key]
                break
        if value is None:
            raise ValueError(f"missing {label}; expected one of {key_candidates}")
        if not isinstance(value, list) or len(value) != 3:
            raise ValueError(f"{label} must be [x, y, z]")
        for item in value:
            float(item)

    def _normalize_payload(self, raw_text: str) -> dict[str, Any]:
        payload = json.loads(raw_text)
        if not isinstance(payload, dict):
            raise ValueError("command JSON must be an object")

        payload.setdefault("id", str(int(time.time() * 1000)))
        mode = str(payload.get("mode") or "coord_only").strip().lower()
        payload["mode"] = mode
        payload.setdefault("frame", payload.get("coord_frame", os.environ.get("COORD_INPUT_FRAME", "world")))

        # Only coordinate/pick-load commands need start/end. Joint and gripper-only
        # commands must pass through without vector validation.
        if mode not in NO_START_END_MODES:
            self._validate_vector(payload, ("start", "start_position", "pick", "pick_position"), "start")
            self._validate_vector(payload, ("end", "goal", "goal_position", "place", "place_position"), "end")
            payload.setdefault("asset", payload.get("asset_name", "Box"))
        else:
            # Keep asset optional for joint/gripper commands. It is irrelevant there.
            if "asset_name" in payload and "asset" not in payload:
                payload["asset"] = payload["asset_name"]

        payload["bridge_received_time"] = time.time()
        return payload

    def _on_command(self, msg: String) -> None:
        try:
            payload = self._normalize_payload(msg.data)
            tmp_path = self.command_file.with_suffix(self.command_file.suffix + ".tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
            tmp_path.replace(self.command_file)
            self.get_logger().info(
                f"wrote command id={payload.get('id')} mode={payload.get('mode')} "
                f"frame={payload.get('frame')}"
            )
        except Exception as exc:
            self.get_logger().error(f"invalid command: {exc}; raw={msg.data!r}")
            error = String()
            error.data = json.dumps({"state": "command_error", "error": str(exc), "raw": msg.data}, ensure_ascii=False)
            self._status_pub.publish(error)

    def _publish_status_from_file(self) -> None:
        try:
            if not self.status_file.exists():
                return
            stat = self.status_file.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
            if stamp == self._last_status_stamp:
                return
            data = self.status_file.read_text()
            json.loads(data)
            msg = String()
            msg.data = data
            self._status_pub.publish(msg)
            self._last_status_stamp = stamp
        except Exception as exc:
            self.get_logger().warn(f"could not publish status file: {exc}")


def main() -> None:
    rclpy.init()
    node = M0609PickLoadFileBridge()
    try:
        rclpy.spin(node)
    except Exception as exc:
        if exc.__class__.__name__ != "ExternalShutdownException":
            raise
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
