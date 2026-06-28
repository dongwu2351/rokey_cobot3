#!/usr/bin/env python3
"""Standalone AMR navigation entrypoint."""

from __future__ import annotations

import argparse

import rclpy
from rclpy.utilities import remove_ros_args

from .amr_navigator import AmrGoal, AmrNavigator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--goal", nargs=3, type=float, metavar=("X", "Y", "YAW_DEG"))
    parser.add_argument("--align-yaw", type=float, default=None)
    parser.add_argument("--fine-distance", type=float, default=None)
    parser.add_argument("--goal-frame", default=None)
    parser.add_argument("--align-frame", default=None)
    parser.add_argument("--base-frame", default=None)
    parser.add_argument("--no-odom-yaw-fallback", action="store_true")
    parser.add_argument("--nav-ready-timeout", type=float, default=None)
    parser.add_argument("--require-nav2-lifecycle", action="store_true")
    return parser.parse_args(remove_ros_args()[1:])


def main() -> None:
    args = parse_args()
    goal = AmrGoal()
    if args.goal is not None:
        goal.goal_x, goal.goal_y, goal.goal_yaw_deg = args.goal
    if args.align_yaw is not None:
        goal.align_yaw_deg = args.align_yaw
    if args.fine_distance is not None:
        goal.fine_distance = args.fine_distance
    if args.goal_frame is not None:
        goal.goal_frame = args.goal_frame
    if args.align_frame is not None:
        goal.align_frame = args.align_frame
    if args.base_frame is not None:
        goal.base_frame = args.base_frame
    if args.no_odom_yaw_fallback:
        goal.use_odom_yaw_fallback = False
    if args.nav_ready_timeout is not None:
        goal.nav_ready_timeout_sec = float(args.nav_ready_timeout)
    if args.require_nav2_lifecycle:
        goal.require_nav2_lifecycle = True

    rclpy.init()
    node = AmrNavigator()

    def on_done(_result) -> None:
        if rclpy.ok():
            rclpy.shutdown()

    try:
        node.start(goal, on_done=on_done)
        if rclpy.ok() and not node.result_reported:
            rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().warning("AMR navigation interrupted by user.")
        node.cleanup()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
