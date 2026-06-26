#!/usr/bin/env python3
"""AMR -> M0609 camera pose -> RGB/depth/pointcloud vision smoke test."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def set_ros_environment_defaults() -> None:
    """Keep the vision entrypoint on the same ROS graph as Isaac/Nav2."""
    os.environ.setdefault("ROS_DOMAIN_ID", "0")
    os.environ.setdefault("ROS_LOCALHOST_ONLY", "0")
    os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")

    fastdds_profile = (
        Path.home() / "IsaacSim-ros_workspaces" / "humble_ws" / "fastdds.xml"
    )
    if (
        os.environ.get("RMW_IMPLEMENTATION") == "rmw_fastrtps_cpp"
        and "FASTRTPS_DEFAULT_PROFILES_FILE" not in os.environ
        and fastdds_profile.is_file()
    ):
        os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = str(fastdds_profile)


set_ros_environment_defaults()

import rclpy
from rclpy.utilities import remove_ros_args

from M0609.robot_arm import PickLoadClient, PickLoadResult
from navigation import AmrGoal, AmrNavigationResult, AmrNavigator
from vision import VisionSnapshotClient, VisionSnapshotResult


DEFAULT_CAMERA_JOINTS_DEG = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
ROS_ENV_KEYS = (
    "ROS_DOMAIN_ID",
    "ROS_LOCALHOST_ONLY",
    "RMW_IMPLEMENTATION",
    "FASTRTPS_DEFAULT_PROFILES_FILE",
)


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
    parser.add_argument(
        "--camera-joints-deg",
        nargs=6,
        type=float,
        default=DEFAULT_CAMERA_JOINTS_DEG,
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
        help="M0609 arm joint 1~6 camera pose in degrees.",
    )
    parser.add_argument("--joint-steps", type=int, default=60)
    parser.add_argument("--joint-timeout", type=float, default=60.0)
    parser.add_argument("--rgb-topic", default="/rgb")
    parser.add_argument("--depth-topic", default="/depth")
    parser.add_argument("--camera-info-topic", default="/camera_info")
    parser.add_argument("--pointcloud-topic", default="/vision_test/pointcloud")
    parser.add_argument("--output-dir", default="captures")
    parser.add_argument("--vision-timeout", type=float, default=10.0)
    parser.add_argument("--pointcloud-stride", type=int, default=2)
    parser.add_argument("--min-depth", type=float, default=0.05)
    parser.add_argument("--max-depth", type=float, default=10.0)
    return parser.parse_args(remove_ros_args()[1:])


def goal_from_args(args: argparse.Namespace) -> AmrGoal:
    goal = AmrGoal()
    if args.goal is not None:
        goal.goal_x, goal.goal_y, goal.goal_yaw_deg = args.goal
    if args.align_yaw is not None:
        goal.align_yaw_deg = float(args.align_yaw)
    if args.fine_distance is not None:
        goal.fine_distance = float(args.fine_distance)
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
    return goal


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    if not rclpy.ok():
        rclpy.init()

    node = AmrNavigator(node_name="main_vision_test")
    node.get_logger().info(
        "ROS env: "
        + ", ".join(f"{key}={os.environ.get(key, '')}" for key in ROS_ENV_KEYS)
    )
    arm_client = PickLoadClient(node)
    vision_client = VisionSnapshotClient(
        node,
        rgb_topic=args.rgb_topic,
        depth_topic=args.depth_topic,
        camera_info_topic=args.camera_info_topic,
        pointcloud_topic=args.pointcloud_topic,
    )
    result_state = {"success": False}

    def finish(success: bool) -> None:
        result_state["success"] = success
        if rclpy.ok():
            rclpy.shutdown()

    def on_vision_done(result: VisionSnapshotResult) -> None:
        finish(result.success)

    def on_joint_done(result: PickLoadResult) -> None:
        if not result.success:
            node.get_logger().error(f"M0609 camera-pose joint command failed: {result.message}")
            finish(False)
            return

        node.get_logger().info("M0609 camera-pose joint command completed; capturing RGB/depth.")
        vision_client.start_capture(
            output_dir=output_dir,
            on_done=on_vision_done,
            timeout_sec=args.vision_timeout,
            sample_stride=args.pointcloud_stride,
            min_depth_m=args.min_depth,
            max_depth_m=args.max_depth,
        )

    def on_amr_done(result: AmrNavigationResult) -> None:
        if not result.success:
            node.get_logger().error(f"AMR stage failed: {result.message}")
            finish(False)
            return

        node.get_logger().info(
            "AMR stage completed; moving M0609 to camera pose "
            f"{list(args.camera_joints_deg)} deg."
        )
        arm_client.send_arm_joints_deg(
            args.camera_joints_deg,
            on_done=on_joint_done,
            steps=args.joint_steps,
            result_timeout_sec=args.joint_timeout,
        )

    try:
        node.start(goal_from_args(args), on_done=on_amr_done)
        if rclpy.ok() and not node.result_reported:
            rclpy.spin(node)
    except KeyboardInterrupt:
        if rclpy.ok():
            node.get_logger().warning("main_vision_test interrupted by user.")
        node.cleanup()
        finish(False)
    finally:
        node.cleanup()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    raise SystemExit(0 if result_state["success"] else 1)


if __name__ == "__main__":
    main()
