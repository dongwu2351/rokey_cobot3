#!/usr/bin/env python3
"""ROS2 <-> Isaac Sim JSON-file bridge for M0609 pick/load commands.

Why this exists:
  Isaac Sim's bundled Python and the system ROS Python can differ, so importing
  rclpy directly inside Isaac Sim may fail on some PCs. This node runs with the
  normal ROS2 Python, receives std_msgs/String JSON commands, writes them to a
  command file that Isaac Sim polls, and republishes Isaac status from a status file.

Command topic payload example:
  {"asset":"Box", "start":[0.30,0.40,0.15], "end":[-0.50,0.0,0.60]}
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
        payload.setdefault("asset", payload.get("asset_name", "Box"))
        payload.setdefault("id", str(int(time.time() * 1000)))
        mode = str(payload.get("mode") or "coord_only").strip().lower()
        non_pick_modes = {
            "joint_control",
            "joint",
            "joints",
            "set_joint",
            "set_joints",
            "arm_joint",
            "arm_joints",
            "arm_joint_control",
            "joint_only",
            "get_joints",
            "query_joints",
            "read_joints",
            "joint_status",
            "gripper_only",
            "set_gripper",
            "gripper",
        }
        pick_close_only_modes = {
            "pick_close_only",
            "pick_only",
            "close_at_pick",
            "pick_and_close",
        }
        move_only_modes = {
            "move_only",
            "move_to",
            "ee_move",
            "end_effector_move",
            "return_to_pick",
        }
        if mode in move_only_modes:
            self._validate_vector(
                payload,
                ("target_position", "target", "goal", "goal_position", "pick_position", "position", "end"),
                "target_position",
            )
        elif mode in pick_close_only_modes:
            self._validate_vector(
                payload,
                ("start", "start_position", "pick", "pick_position"),
                "pick_position",
            )
        elif mode not in non_pick_modes:
            self._validate_vector(payload, ("start", "start_position", "pick", "pick_position"), "start")
            self._validate_vector(payload, ("end", "goal", "goal_position", "place", "place_position"), "end")
        payload["bridge_received_time"] = time.time()
        return payload

    def _on_command(self, msg: String) -> None:
        try:
            payload = self._normalize_payload(msg.data)
            tmp_path = self.command_file.with_suffix(self.command_file.suffix + ".tmp")
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(self.command_file)
            self.get_logger().info(
                f"wrote command id={payload.get('id')} "
                f"mode={payload.get('mode', 'coord_only')} asset={payload.get('asset')}"
            )
        except Exception as exc:
            self.get_logger().error(f"invalid pick/load command: {exc}; raw={msg.data!r}")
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
            data = self.status_file.read_text(encoding="utf-8")
            # Ensure it is valid JSON before publishing.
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
        # Isaac runner may terminate this bridge while rclpy is spinning.
        # Avoid printing a confusing second traceback during normal shutdown.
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
