#!/usr/bin/env python3
"""Top-level AMR -> M0609 pick/load orchestrator."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Sequence

import rclpy
from rclpy.utilities import remove_ros_args

from M0609.robot_arm import PickLoadClient, PickLoadRequest, PickLoadResult
from navigation import AmrGoal, AmrNavigationResult, AmrNavigator


DEFAULT_PICK_POSITION = [4.907639, 6.904580, 0.252067]
DEFAULT_DROP_POSITION = [3.632485, 6.064734, 0.340]
DEFAULT_GRIPPER_WIDTH_M = 0.05


def _copy_vec3(values: Sequence[float], label: str) -> list[float]:
    if len(values) != 3:
        raise ValueError(f"{label} must contain exactly 3 values")
    return [float(values[0]), float(values[1]), float(values[2])]


@dataclass
class TaskRequest:
    amr_goal: AmrGoal = field(default_factory=AmrGoal)
    pick_start: list[float] = field(default_factory=lambda: DEFAULT_PICK_POSITION.copy())
    pick_end: list[float] = field(default_factory=lambda: DEFAULT_DROP_POSITION.copy())
    frame: str = "world"
    gripper_width_m: float | None = DEFAULT_GRIPPER_WIDTH_M
    gripper_width_mm: float | None = None
    gripper_close_joint: float | None = None
    command_repeat: int = 3
    command_period: float = 0.20
    pick_status_timeout_sec: float | None = 120.0


def run_task(request: TaskRequest) -> bool:
    """Run AMR navigation first, then send the M0609 pick/load command."""
    if not rclpy.ok():
        rclpy.init()

    node = AmrNavigator(node_name="main_1_orchestrator")
    arm_client = PickLoadClient(node)
    result_state = {"success": False}

    def finish(success: bool) -> None:
        result_state["success"] = success
        if rclpy.ok():
            rclpy.shutdown()

    def on_arm_done(result: PickLoadResult) -> None:
        finish(result.success)

    def on_amr_done(result: AmrNavigationResult) -> None:
        if not result.success:
            node.get_logger().error(f"AMR stage failed: {result.message}")
            finish(False)
            return

        node.get_logger().info("AMR stage completed; starting M0609 pick/load.")
        arm_request = PickLoadRequest(
            start=request.pick_start,
            end=request.pick_end,
            frame=request.frame,
            gripper_width_m=request.gripper_width_m,
            gripper_width_mm=request.gripper_width_mm,
            gripper_close_joint=request.gripper_close_joint,
        )
        arm_client.send(
            arm_request,
            on_done=on_arm_done,
            repeat=request.command_repeat,
            period=request.command_period,
            result_timeout_sec=request.pick_status_timeout_sec,
        )

    try:
        node.start(request.amr_goal, on_done=on_amr_done)
        if rclpy.ok() and not node.result_reported:
            rclpy.spin(node)
    except KeyboardInterrupt:
        if rclpy.ok():
            node.get_logger().warning("main_1 interrupted by user.")
        node.cleanup()
        finish(False)
    finally:
        node.cleanup()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    return bool(result_state["success"])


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
    parser.add_argument("--pick", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--drop", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--frame",
        default="world",
        choices=["world", "robot_local"],
        help="Coordinate frame for pick/drop coordinates.",
    )
    parser.add_argument("--gripper-width-m", type=float, default=DEFAULT_GRIPPER_WIDTH_M)
    parser.add_argument("--gripper-width-mm", type=float, default=None)
    parser.add_argument("--gripper-close-joint", type=float, default=None)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--period", type=float, default=0.20)
    parser.add_argument("--pick-status-timeout", type=float, default=120.0)
    return parser.parse_args(remove_ros_args()[1:])


def request_from_args(args: argparse.Namespace) -> TaskRequest:
    amr_goal = AmrGoal()
    if args.goal is not None:
        amr_goal.goal_x, amr_goal.goal_y, amr_goal.goal_yaw_deg = args.goal
    if args.align_yaw is not None:
        amr_goal.align_yaw_deg = float(args.align_yaw)
    if args.fine_distance is not None:
        amr_goal.fine_distance = float(args.fine_distance)
    if args.goal_frame is not None:
        amr_goal.goal_frame = args.goal_frame
    if args.align_frame is not None:
        amr_goal.align_frame = args.align_frame
    if args.base_frame is not None:
        amr_goal.base_frame = args.base_frame
    if args.no_odom_yaw_fallback:
        amr_goal.use_odom_yaw_fallback = False
    if args.nav_ready_timeout is not None:
        amr_goal.nav_ready_timeout_sec = float(args.nav_ready_timeout)

    pick_start = (
        DEFAULT_PICK_POSITION.copy()
        if args.pick is None
        else _copy_vec3(args.pick, "pick")
    )
    pick_end = (
        DEFAULT_DROP_POSITION.copy()
        if args.drop is None
        else _copy_vec3(args.drop, "drop")
    )

    return TaskRequest(
        amr_goal=amr_goal,
        pick_start=pick_start,
        pick_end=pick_end,
        frame=args.frame,
        gripper_width_m=args.gripper_width_m,
        gripper_width_mm=args.gripper_width_mm,
        gripper_close_joint=args.gripper_close_joint,
        command_repeat=args.repeat,
        command_period=args.period,
        pick_status_timeout_sec=args.pick_status_timeout,
    )


def main() -> None:
    request = request_from_args(parse_args())
    success = run_task(request)
    raise SystemExit(0 if success else 1)


if __name__ == "__main__":
    main()
