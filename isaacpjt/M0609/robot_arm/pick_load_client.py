#!/usr/bin/env python3
"""ROS client for M0609 coordinate-only pick/load commands."""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:
    from rclpy.node import Node


DEFAULT_COMMAND_TOPIC = "/m0609/pick_load_command"
DEFAULT_STATUS_TOPIC = "/m0609/pick_load_status"
DEFAULT_FRAME = "world"
DEFAULT_GRIPPER_WIDTH_M = 0.05

DONE_STATES = {"done", "joint_done", "gripper_done"}
ERROR_STATES = {"error", "command_error", "failed", "joint_error", "gripper_error"}


@dataclass
class PickLoadRequest:
    start: Sequence[float]
    end: Sequence[float]
    frame: str = DEFAULT_FRAME
    gripper_width_m: float | None = DEFAULT_GRIPPER_WIDTH_M
    gripper_width_mm: float | None = None
    gripper_close_joint: float | None = None
    command_id: str | None = None
    mode: str = "coord_only"
    metadata: dict[str, Any] | None = None


@dataclass
class PickLoadResult:
    success: bool
    state: str
    status: dict[str, Any]
    message: str


PickLoadDoneCallback = Callable[[PickLoadResult], None]


def _vec3(values: Sequence[float], label: str) -> list[float]:
    if len(values) != 3:
        raise ValueError(f"{label} must contain exactly 3 values")
    return [float(values[0]), float(values[1]), float(values[2])]


def build_pick_load_payload(request: PickLoadRequest) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": request.command_id or str(int(time.time() * 1000)),
        "mode": request.mode,
        "frame": request.frame,
        "start": _vec3(request.start, "start"),
        "end": _vec3(request.end, "end"),
    }

    if request.gripper_close_joint is not None:
        payload["gripper_close_joint"] = float(request.gripper_close_joint)
    if request.gripper_width_m is not None:
        payload["gripper_width_m"] = float(request.gripper_width_m)
    if request.gripper_width_mm is not None:
        payload["gripper_width_mm"] = float(request.gripper_width_mm)
    if request.metadata:
        payload["vlm_pick"] = dict(request.metadata)

    return payload


class PickLoadClient:
    """Publish M0609 pick/load commands and watch status on the same ROS node."""

    def __init__(
        self,
        node: Node,
        command_topic: str = DEFAULT_COMMAND_TOPIC,
        status_topic: str = DEFAULT_STATUS_TOPIC,
    ) -> None:
        from std_msgs.msg import String

        self.node = node
        self.command_topic = command_topic
        self.status_topic = status_topic
        self.string_msg_type = String
        self.command_pub = node.create_publisher(String, command_topic, 10)
        self.status_sub = node.create_subscription(
            String,
            status_topic,
            self._status_callback,
            10,
        )

        self.active_command_id: str | None = None
        self.done_callback: PickLoadDoneCallback | None = None
        self.timeout_timer = None
        self.repeat_timer = None
        self.pending_msg: String | None = None
        self.remaining_repeats = 0

    def send(
        self,
        request: PickLoadRequest,
        on_done: PickLoadDoneCallback | None = None,
        repeat: int = 3,
        period: float = 0.20,
        result_timeout_sec: float | None = 120.0,
        discovery_timeout_sec: float = 0.0,
    ) -> str:
        payload = build_pick_load_payload(request)
        return self.send_payload(
            payload,
            on_done=on_done,
            repeat=repeat,
            period=period,
            result_timeout_sec=result_timeout_sec,
            discovery_timeout_sec=discovery_timeout_sec,
        )

    def send_payload(
        self,
        payload: dict[str, Any],
        on_done: PickLoadDoneCallback | None = None,
        repeat: int = 3,
        period: float = 0.20,
        result_timeout_sec: float | None = 120.0,
        discovery_timeout_sec: float = 0.0,
    ) -> str:
        payload = dict(payload)
        payload.setdefault("id", str(int(time.time() * 1000)))
        payload.setdefault("mode", "coord_only")
        payload.setdefault("frame", DEFAULT_FRAME)

        self.active_command_id = str(payload["id"])
        self.done_callback = on_done
        self._cancel_timeout_timer()
        self._cancel_repeat_timer()

        subscriber_count = self._wait_for_subscriber(discovery_timeout_sec)
        if subscriber_count <= 0:
            self.node.get_logger().warning(
                f"no subscriber detected on {self.command_topic}; command may be lost"
            )
        else:
            self.node.get_logger().info(
                f"subscriber detected on {self.command_topic}: count={subscriber_count}"
            )

        msg = self.string_msg_type()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self.pending_msg = msg
        self.remaining_repeats = max(1, int(repeat))
        self._publish_pending_once()

        if self.remaining_repeats > 0:
            self.repeat_timer = self.node.create_timer(
                max(0.0, float(period)),
                self._publish_pending_once,
            )

        if result_timeout_sec is not None and on_done is not None:
            self.timeout_timer = self.node.create_timer(
                max(0.1, float(result_timeout_sec)),
                self._handle_timeout,
            )

        self.node.get_logger().info(f"sent M0609 pick/load command: {msg.data}")
        return self.active_command_id

    def _wait_for_subscriber(self, timeout_sec: float) -> int:
        subscriber_count = self.command_pub.get_subscription_count()
        if subscriber_count > 0 or timeout_sec <= 0.0:
            return subscriber_count

        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        while subscriber_count <= 0 and time.monotonic() < deadline:
            try:
                import rclpy

                rclpy.spin_once(self.node, timeout_sec=0.05)
            except Exception:
                time.sleep(0.05)
            subscriber_count = self.command_pub.get_subscription_count()
        return subscriber_count

    def send_arm_joints_deg(
        self,
        joints_deg: Sequence[float],
        on_done: PickLoadDoneCallback | None = None,
        steps: int = 60,
        repeat: int = 3,
        period: float = 0.20,
        result_timeout_sec: float | None = 60.0,
    ) -> str:
        if len(joints_deg) != 6:
            raise ValueError("joints_deg must contain exactly 6 values")

        payload = {
            "id": str(int(time.time() * 1000)),
            "mode": "joint_control",
            "frame": DEFAULT_FRAME,
            "arm_joints_deg": [float(value) for value in joints_deg],
            "joint_steps": int(steps),
        }
        return self.send_payload(
            payload,
            on_done=on_done,
            repeat=repeat,
            period=period,
            result_timeout_sec=result_timeout_sec,
        )

    def _publish_pending_once(self) -> None:
        if self.pending_msg is None or self.remaining_repeats <= 0:
            self._cancel_repeat_timer()
            return

        self.command_pub.publish(self.pending_msg)
        self.remaining_repeats -= 1

        if self.remaining_repeats <= 0:
            self._cancel_repeat_timer()

    def _status_callback(self, msg: String) -> None:
        try:
            status = json.loads(msg.data)
        except json.JSONDecodeError as error:
            self.node.get_logger().warning(f"failed to parse pick/load status JSON: {error}")
            return

        status_state = str(status.get("state", ""))
        status_id = status.get("id")

        if (
            self.active_command_id is not None
            and status_id is not None
            and str(status_id) != self.active_command_id
        ):
            return

        if status_state == "running":
            self.node.get_logger().info(
                "M0609 pick/load running...",
                throttle_duration_sec=1.0,
            )
            return

        if status_state in DONE_STATES:
            self._finish(True, status_state, status, "M0609 pick/load completed.")
        elif status_state in ERROR_STATES:
            self._finish(False, status_state, status, f"M0609 pick/load failed: {status}")

    def _handle_timeout(self) -> None:
        status = {
            "state": "timeout",
            "id": self.active_command_id,
        }
        self._finish(False, "timeout", status, "Timed out waiting for M0609 pick/load status.")

    def _finish(
        self,
        success: bool,
        state: str,
        status: dict[str, Any],
        message: str,
    ) -> None:
        self._cancel_timeout_timer()
        self._cancel_repeat_timer()

        callback = self.done_callback
        self.done_callback = None
        self.active_command_id = None
        self.pending_msg = None
        self.remaining_repeats = 0

        if success:
            self.node.get_logger().info(message)
        else:
            self.node.get_logger().error(message)

        if callback is not None:
            callback(
                PickLoadResult(
                    success=success,
                    state=state,
                    status=status,
                    message=message,
                )
            )

    def _cancel_timeout_timer(self) -> None:
        if self.timeout_timer is not None:
            self.timeout_timer.cancel()
            self.timeout_timer = None

    def _cancel_repeat_timer(self) -> None:
        if self.repeat_timer is not None:
            self.repeat_timer.cancel()
            self.repeat_timer = None
