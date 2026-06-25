#!/usr/bin/env python3
"""Standalone AMR navigation entrypoint."""

from __future__ import annotations

import argparse

import rclpy

from .amr_navigator import AmrGoal, AmrNavigator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--goal", nargs=3, type=float, metavar=("X", "Y", "YAW_DEG"))
    parser.add_argument("--align-yaw", type=float, default=None)
    parser.add_argument("--fine-distance", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    goal = AmrGoal()
    if args.goal is not None:
        goal.goal_x, goal.goal_y, goal.goal_yaw_deg = args.goal
    if args.align_yaw is not None:
        goal.align_yaw_deg = args.align_yaw
    if args.fine_distance is not None:
        goal.fine_distance = args.fine_distance

    rclpy.init()
    node = AmrNavigator()

    def on_done(_result) -> None:
        if rclpy.ok():
            rclpy.shutdown()

    try:
        node.start(goal, on_done=on_done)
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
