#!/usr/bin/env python3
"""Send coordinate-only pick/load command to /m0609/pick_load_command."""

import argparse
import json
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--end", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--topic", default="/m0609/pick_load_command")
    parser.add_argument(
        "--frame",
        default="world",
        choices=["world", "odom", "map", "robot_local", "base", "base_link"],
        help=(
            "Coordinate frame of --start/--end. odom/map are treated as "
            "world passthrough by the Isaac controller."
        ),
    )
    parser.add_argument("--gripper-close-joint", type=float, default=None, help="Direct close joint target copied to both gripper links. 0.0=open, about 0.5=strongly closed")
    parser.add_argument("--gripper-close-joints", nargs=2, type=float, default=None, metavar=("LEFT", "RIGHT"), help="Direct close joint targets for the two gripper links/fingers")
    parser.add_argument("--gripper-link-values", nargs=2, type=float, default=None, metavar=("LEFT", "RIGHT"), help="Alias of --gripper-close-joints")
    parser.add_argument("--gripper-only", action="store_true", help="Only set the gripper link/joint values. Does not require --start/--end and does not run pick/place")
    parser.add_argument("--gripper-width-m", type=float, default=None, help="Desired gripper finger gap in meters. Converted to close joint in Isaac")
    parser.add_argument("--gripper-width-mm", type=float, default=None, help="Desired gripper finger gap in millimeters. Converted to close joint in Isaac")

    # M0609 arm joint 1~6 control. Values are degrees/radians for the six arm joints,
    # not gripper joints. The gripper DOFs are preserved.
    parser.add_argument("--get-joints", action="store_true", help="Query current M0609 arm joint 1~6 values. Does not require --start/--end")
    parser.add_argument("--arm-joints-deg", nargs=6, type=float, default=None, metavar=("J1", "J2", "J3", "J4", "J5", "J6"), help="Set all six M0609 arm joints in degrees")
    parser.add_argument("--arm-joints-rad", nargs=6, type=float, default=None, metavar=("J1", "J2", "J3", "J4", "J5", "J6"), help="Set all six M0609 arm joints in radians")
    parser.add_argument("--joint-index", type=int, default=None, help="Set only one M0609 arm joint. 1~6")
    parser.add_argument("--joint-name", default=None, help="Set one joint by robot.dof_names entry instead of 1~6 index")
    parser.add_argument("--joint-deg", type=float, default=None, help="Target angle for --joint-index/--joint-name in degrees")
    parser.add_argument("--joint-rad", type=float, default=None, help="Target angle for --joint-index/--joint-name in radians")
    parser.add_argument("--joint-steps", type=int, default=60, help="Interpolation steps for joint commands")

    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--period", type=float, default=0.20)
    parser.add_argument("--raw-json", default="")
    args = parser.parse_args()

    if args.raw_json:
        payload = json.loads(args.raw_json)
        payload.setdefault("mode", "coord_only")
        payload.setdefault("frame", args.frame)
        payload.setdefault("id", str(int(time.time() * 1000)))
    else:
        has_pair = args.gripper_close_joints is not None or args.gripper_link_values is not None
        has_any_gripper_value = (
            args.gripper_close_joint is not None
            or has_pair
            or args.gripper_width_m is not None
            or args.gripper_width_mm is not None
        )
        has_all_joint_values = args.arm_joints_deg is not None or args.arm_joints_rad is not None
        has_single_joint_value = args.joint_index is not None or args.joint_name is not None or args.joint_deg is not None or args.joint_rad is not None
        has_joint_command = args.get_joints or has_all_joint_values or has_single_joint_value

        if args.get_joints:
            payload = {
                "id": str(int(time.time() * 1000)),
                "mode": "get_joints",
                "frame": args.frame,
            }
        elif has_joint_command:
            if has_all_joint_values and has_single_joint_value:
                parser.error("Use either --arm-joints-deg/--arm-joints-rad OR --joint-index/--joint-name with --joint-deg/--joint-rad, not both")
            payload = {
                "id": str(int(time.time() * 1000)),
                "mode": "joint_control",
                "frame": args.frame,
                "joint_steps": int(args.joint_steps),
            }
            if args.arm_joints_deg is not None:
                payload["arm_joints_deg"] = [float(v) for v in args.arm_joints_deg]
            if args.arm_joints_rad is not None:
                payload["arm_joints_rad"] = [float(v) for v in args.arm_joints_rad]
            if args.joint_index is not None:
                if args.joint_index < 1 or args.joint_index > 6:
                    parser.error("--joint-index must be 1~6")
                payload["joint_index"] = int(args.joint_index)
            if args.joint_name is not None:
                payload["joint_name"] = str(args.joint_name)
            if args.joint_deg is not None and args.joint_rad is not None:
                parser.error("Use either --joint-deg or --joint-rad, not both")
            if args.joint_deg is not None:
                payload["joint_deg"] = float(args.joint_deg)
            if args.joint_rad is not None:
                payload["joint_rad"] = float(args.joint_rad)
            if (args.joint_index is not None or args.joint_name is not None) and args.joint_deg is None and args.joint_rad is None:
                parser.error("single joint command requires --joint-deg or --joint-rad")
            if (args.joint_deg is not None or args.joint_rad is not None) and args.joint_index is None and args.joint_name is None:
                parser.error("single joint command requires --joint-index 1~6 or --joint-name")
        elif args.gripper_only:
            if not has_any_gripper_value:
                parser.error("--gripper-only requires one of --gripper-close-joint, --gripper-close-joints, --gripper-link-values, --gripper-width-m, or --gripper-width-mm")
            payload = {
                "id": str(int(time.time() * 1000)),
                "mode": "gripper_only",
                "frame": args.frame,
            }
        else:
            if args.start is None or args.end is None:
                parser.error("--start and --end are required unless --gripper-only, --get-joints, or joint command options are used")
            payload = {
                "id": str(int(time.time() * 1000)),
                "mode": "coord_only",
                "frame": args.frame,
                "start": list(args.start),
                "end": list(args.end),
            }

        if args.gripper_close_joints is not None:
            payload["gripper_close_joints"] = [float(v) for v in args.gripper_close_joints]
        if args.gripper_link_values is not None:
            payload["gripper_link_values"] = [float(v) for v in args.gripper_link_values]
        if args.gripper_close_joint is not None:
            payload["gripper_close_joint"] = float(args.gripper_close_joint)
        if args.gripper_width_m is not None:
            payload["gripper_width_m"] = float(args.gripper_width_m)
        if args.gripper_width_mm is not None:
            payload["gripper_width_mm"] = float(args.gripper_width_mm)

    rclpy.init()
    node = Node("m0609_coord_only_command_sender")
    pub = node.create_publisher(String, args.topic, 10)

    # Give discovery time and report whether a subscriber exists.
    deadline = time.time() + 3.0
    sub_count = 0
    while time.time() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
        sub_count = pub.get_subscription_count()
        if sub_count > 0:
            break
        time.sleep(0.05)

    if sub_count <= 0:
        node.get_logger().warn(f"no subscriber detected on {args.topic}; command may be lost")
    else:
        node.get_logger().info(f"subscriber detected on {args.topic}: count={sub_count}")

    msg = String()
    msg.data = json.dumps(payload, ensure_ascii=False)
    for _ in range(max(1, args.repeat)):
        pub.publish(msg)
        rclpy.spin_once(node, timeout_sec=0.05)
        time.sleep(max(0.0, args.period))

    node.get_logger().info(f"sent: {msg.data}")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
