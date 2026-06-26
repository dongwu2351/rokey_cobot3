#!/usr/bin/env python3
"""Monitor M0609 pick/load ROS2 publishers, subscribers, and JSON commands."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


def _timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _node_full_name(info: Any) -> str:
    namespace = getattr(info, "node_namespace", "") or ""
    name = getattr(info, "node_name", "") or "(unknown)"
    if namespace in ("", "/"):
        return f"/{name}"
    return f"{namespace.rstrip('/')}/{name}"


def _qos_text(info: Any) -> str:
    qos = getattr(info, "qos_profile", None)
    if qos is None:
        return ""
    parts = []
    for name in ("reliability", "durability", "history", "depth"):
        value = getattr(qos, name, None)
        if value is not None:
            parts.append(f"{name}={value}")
    return ", ".join(parts)


def _compact_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, list):
        return "[" + ", ".join(_compact_value(item) for item in value[:6]) + (
            ", ..." if len(value) > 6 else ""
        ) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(
            f"{key}={_compact_value(item)}" for key, item in list(value.items())[:6]
        ) + ("..." if len(value) > 6 else "") + "}"
    return str(value)


def _payload_summary(payload: Any) -> str:
    if not isinstance(payload, dict):
        return f"type={type(payload).__name__}: {_compact_value(payload)}"
    priority = (
        "id",
        "state",
        "mode",
        "frame",
        "start",
        "end",
        "pick_position_world",
        "drop_position_world",
        "error",
        "message",
    )
    parts = []
    for key in priority:
        if key in payload:
            parts.append(f"{key}={_compact_value(payload[key])}")
    for key, value in payload.items():
        if key not in priority:
            parts.append(f"{key}={_compact_value(value)}")
        if len(parts) >= 10:
            break
    return ", ".join(parts) if parts else "{}"


class PickLoadRosMonitor(Node):
    def __init__(
        self,
        command_topic: str,
        status_topic: str,
        graph_period: float,
        print_full_json: bool,
        hide_self: bool,
    ) -> None:
        super().__init__("m0609_pick_load_ros_monitor")
        self.command_topic = command_topic
        self.status_topic = status_topic
        self.print_full_json = print_full_json
        self.hide_self = hide_self

        self.create_subscription(String, self.command_topic, self._on_command, 10)
        self.create_subscription(String, self.status_topic, self._on_status, 10)
        self.create_timer(max(0.2, float(graph_period)), self._print_graph)

        print(f"[{_timestamp()}] monitor started")
        print(f"  command topic = {self.command_topic}")
        print(f"  status topic  = {self.status_topic}")
        print("  waiting for ROS graph and messages...")

    def _is_self_endpoint(self, info: Any) -> bool:
        return _node_full_name(info) == self.get_fully_qualified_name()

    def _filtered(self, infos: list[Any]) -> list[Any]:
        if not self.hide_self:
            return infos
        return [info for info in infos if not self._is_self_endpoint(info)]

    def _print_endpoints(self, label: str, infos: list[Any]) -> None:
        print(f"  {label}:")
        if not infos:
            print("    - none")
            return
        for info in infos:
            suffix = " (self monitor)" if self._is_self_endpoint(info) else ""
            topic_type = str(getattr(info, "topic_type", "") or "")
            type_text = f" type={topic_type}" if topic_type else ""
            qos = _qos_text(info)
            qos_text = f" qos=[{qos}]" if qos else ""
            print(f"    - {_node_full_name(info)}{suffix}{type_text}{qos_text}")

    def _print_topic_graph(self, topic: str) -> None:
        pubs = self._filtered(list(self.get_publishers_info_by_topic(topic)))
        subs = self._filtered(list(self.get_subscriptions_info_by_topic(topic)))
        print(f"[{_timestamp()}] ROS graph: {topic}")
        self._print_endpoints("publishers", pubs)
        self._print_endpoints("subscribers", subs)

    def _print_graph(self) -> None:
        self._print_topic_graph(self.command_topic)
        self._print_topic_graph(self.status_topic)

    def _parse_message(self, msg: String) -> tuple[Any | None, str | None]:
        try:
            return json.loads(msg.data), None
        except json.JSONDecodeError as exc:
            return None, str(exc)

    def _print_payload(self, label: str, topic: str, msg: String) -> None:
        payload, error = self._parse_message(msg)
        print(f"[{_timestamp()}] {label}: {topic}")
        if error is not None:
            print(f"  json parse error = {error}")
            print(f"  raw = {msg.data}")
            return
        if self.print_full_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"  summary = {_payload_summary(payload)}")

    def _on_command(self, msg: String) -> None:
        self._print_payload("COMMAND received", self.command_topic, msg)

    def _on_status(self, msg: String) -> None:
        self._print_payload("STATUS received", self.status_topic, msg)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print M0609 pick/load ROS2 publisher/subscriber graph and JSON command/status payloads."
    )
    parser.add_argument("--command-topic", default=os.environ.get("ROS_COMMAND_TOPIC", "/m0609/pick_load_command"))
    parser.add_argument("--status-topic", default=os.environ.get("ROS_STATUS_TOPIC", "/m0609/pick_load_status"))
    parser.add_argument("--graph-period", type=float, default=2.0, help="Seconds between publisher/subscriber graph prints")
    parser.add_argument("--full-json", action="store_true", help="Print pretty JSON payloads, not only one-line summaries")
    parser.add_argument("--hide-self", action="store_true", help="Hide this monitor node from subscriber lists")
    args = parser.parse_args()

    rclpy.init()
    node = PickLoadRosMonitor(
        command_topic=args.command_topic,
        status_topic=args.status_topic,
        graph_period=args.graph_period,
        print_full_json=args.full_json,
        hide_self=args.hide_self,
    )
    try:
        rclpy.spin(node)
    except Exception as exc:
        if exc.__class__.__name__ != "ExternalShutdownException":
            raise
    finally:
        try:
            node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    main()
