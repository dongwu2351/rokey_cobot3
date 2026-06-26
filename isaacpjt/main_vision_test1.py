#!/usr/bin/env python3
"""Print RGB/depth stats from the camera center ROI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import time

import numpy as np


def set_ros_environment_defaults() -> None:
    """Keep this test on the same ROS graph as Isaac/Nav2."""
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
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CameraInfo, Image, JointState

from M0609.robot_arm import PickLoadClient, PickLoadResult


DEFAULT_RGB_TOPIC = "/rgb"
DEFAULT_DEPTH_TOPIC = "/depth"
DEFAULT_CAMERA_INFO_TOPIC = "/camera_info"
DEFAULT_JOINT_STATE_TOPIC = "/m0609/joint_states"
DEFAULT_JOINT_COMMAND_TOPIC = "/m0609/joint_command"
DEFAULT_ARM_JOINT_NAMES = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
DEFAULT_CAMERA_JOINTS_DEG = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
DEFAULT_CENTER_FRACTION = 0.30
DEFAULT_MIN_DEPTH_M = 0.15
DEFAULT_MAX_DEPTH_M = 10.0
DEFAULT_JOINT_TOLERANCE_DEG = 1.0
ROS_ENV_KEYS = (
    "ROS_DOMAIN_ID",
    "ROS_LOCALHOST_ONLY",
    "RMW_IMPLEMENTATION",
    "FASTRTPS_DEFAULT_PROFILES_FILE",
)


@dataclass
class RoiStats:
    roi: tuple[int, int, int, int]
    valid_count: int
    total_count: int
    depth_mean_m: float
    depth_min_m: float
    depth_max_m: float
    rgb_mean: tuple[float, float, float] | None = None
    camera_xyz_mean_m: tuple[float, float, float] | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb-topic", default=DEFAULT_RGB_TOPIC)
    parser.add_argument("--depth-topic", default=DEFAULT_DEPTH_TOPIC)
    parser.add_argument("--camera-info-topic", default=DEFAULT_CAMERA_INFO_TOPIC)
    parser.add_argument("--joint-state-topic", default=DEFAULT_JOINT_STATE_TOPIC)
    parser.add_argument("--joint-command-topic", default=DEFAULT_JOINT_COMMAND_TOPIC)
    parser.add_argument("--center-fraction", type=float, default=DEFAULT_CENTER_FRACTION)
    parser.add_argument("--min-depth", type=float, default=DEFAULT_MIN_DEPTH_M)
    parser.add_argument("--max-depth", type=float, default=DEFAULT_MAX_DEPTH_M)
    parser.add_argument(
        "--joint-command-mode",
        choices=("direct", "pick-load"),
        default="direct",
        help="direct publishes JointState to /m0609/joint_command; pick-load uses the M0609 bridge.",
    )
    parser.add_argument(
        "--camera-joints-deg",
        nargs=6,
        type=float,
        default=DEFAULT_CAMERA_JOINTS_DEG,
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
    )
    parser.add_argument("--joint-steps", type=int, default=60)
    parser.add_argument("--joint-timeout", type=float, default=60.0)
    parser.add_argument("--command-subscriber-timeout", type=float, default=5.0)
    parser.add_argument("--command-repeat", type=int, default=3)
    parser.add_argument("--command-period", type=float, default=0.20)
    parser.add_argument("--post-joint-settle-sec", type=float, default=0.5)
    parser.add_argument("--joint-tolerance-deg", type=float, default=DEFAULT_JOINT_TOLERANCE_DEG)
    parser.add_argument("--skip-joint-command", action="store_true")
    parser.add_argument("--vision-timeout", type=float, default=10.0)
    parser.add_argument("--timeout", dest="vision_timeout", type=float)
    parser.add_argument("--continuous", action="store_true")
    return parser.parse_args(remove_ros_args()[1:])


def depth_to_meters(depth_raw, encoding: str) -> np.ndarray:
    depth = np.asarray(depth_raw)
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    if encoding == "16UC1":
        return depth.astype(np.float32) / 1000.0
    return depth.astype(np.float32)


def center_roi_bounds(
    width: int,
    height: int,
    center_fraction: float,
) -> tuple[int, int, int, int]:
    fraction = min(1.0, max(0.01, float(center_fraction)))
    roi_width = max(1, int(round(width * fraction)))
    roi_height = max(1, int(round(height * fraction)))
    x0 = max(0, (width - roi_width) // 2)
    y0 = max(0, (height - roi_height) // 2)
    x1 = min(width, x0 + roi_width)
    y1 = min(height, y0 + roi_height)
    return x0, y0, x1, y1


def scale_camera_info_to_depth(
    camera_info: CameraInfo,
    depth_width: int,
    depth_height: int,
) -> tuple[float, float, float, float]:
    k = np.array(camera_info.k, dtype=np.float64).reshape(3, 3)
    fx = float(k[0, 0])
    fy = float(k[1, 1])
    cx = float(k[0, 2])
    cy = float(k[1, 2])

    if camera_info.width and camera_info.width != depth_width:
        scale_x = float(depth_width) / float(camera_info.width)
        fx *= scale_x
        cx *= scale_x
    if camera_info.height and camera_info.height != depth_height:
        scale_y = float(depth_height) / float(camera_info.height)
        fy *= scale_y
        cy *= scale_y

    return fx, fy, cx, cy


def calculate_roi_stats(
    rgb: np.ndarray | None,
    depth_m: np.ndarray,
    center_fraction: float,
    min_depth_m: float,
    max_depth_m: float,
    camera_info: CameraInfo | None = None,
) -> RoiStats | None:
    height, width = depth_m.shape[:2]
    x0, y0, x1, y1 = center_roi_bounds(width, height, center_fraction)
    depth_roi = depth_m[y0:y1, x0:x1]

    valid_mask = (
        np.isfinite(depth_roi)
        & (depth_roi >= float(min_depth_m))
        & (depth_roi <= float(max_depth_m))
    )
    valid_depth = depth_roi[valid_mask]
    if valid_depth.size == 0:
        return None

    rgb_mean = None
    if rgb is not None and rgb.size:
        rgb_height, rgb_width = rgb.shape[:2]
        rgb_x0 = int(round(x0 * rgb_width / width))
        rgb_x1 = int(round(x1 * rgb_width / width))
        rgb_y0 = int(round(y0 * rgb_height / height))
        rgb_y1 = int(round(y1 * rgb_height / height))
        rgb_roi = rgb[rgb_y0:rgb_y1, rgb_x0:rgb_x1]
        if rgb_roi.size:
            rgb_mean_arr = np.mean(rgb_roi.reshape(-1, rgb_roi.shape[-1]), axis=0)
            rgb_mean = tuple(float(value) for value in rgb_mean_arr[:3])

    xyz_mean = None
    if camera_info is not None:
        fx, fy, cx, cy = scale_camera_info_to_depth(camera_info, width, height)
        ys, xs = np.mgrid[y0:y1, x0:x1]
        xs = xs[valid_mask].astype(np.float32)
        ys = ys[valid_mask].astype(np.float32)
        zs = valid_depth.astype(np.float32)
        points_x = (xs - cx) * zs / fx
        points_y = (ys - cy) * zs / fy
        xyz_mean = (
            float(np.mean(points_x)),
            float(np.mean(points_y)),
            float(np.mean(zs)),
        )

    return RoiStats(
        roi=(x0, y0, x1, y1),
        valid_count=int(valid_depth.size),
        total_count=int(depth_roi.size),
        depth_mean_m=float(np.mean(valid_depth)),
        depth_min_m=float(np.min(valid_depth)),
        depth_max_m=float(np.max(valid_depth)),
        rgb_mean=rgb_mean,
        camera_xyz_mean_m=xyz_mean,
    )


class CenterDepthStatsNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("main_vision_test1")
        self.args = args
        self.bridge = CvBridge()
        self.latest_rgb: np.ndarray | None = None
        self.latest_depth_m: np.ndarray | None = None
        self.latest_depth_encoding = ""
        self.latest_camera_info: CameraInfo | None = None
        self.latest_joint_state: JointState | None = None
        self.capture_enabled = False
        self.printed_once = False
        self.done = False
        self.arm_client: PickLoadClient | None = None
        self.direct_joint_pub = None
        self.start_joint_timer = None
        self.command_wait_started_at: float | None = None
        self.vision_timeout_timer = None
        self.post_joint_settle_timer = None
        self.direct_joint_timer = None
        self.direct_joint_started_at: float | None = None
        self.direct_joint_names: list[str] | None = None
        self.direct_joint_positions: list[float] | None = None
        self.direct_target_by_name: dict[str, float] = {}

        self.create_subscription(
            Image,
            args.rgb_topic,
            self.rgb_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image,
            args.depth_topic,
            self.depth_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            CameraInfo,
            args.camera_info_topic,
            self.camera_info_callback,
            qos_profile_sensor_data,
        )
        if args.joint_command_mode == "direct":
            self.create_subscription(
                JointState,
                args.joint_state_topic,
                self.joint_state_callback,
                10,
            )
            self.direct_joint_pub = self.create_publisher(
                JointState,
                args.joint_command_topic,
                10,
            )
        else:
            self.arm_client = PickLoadClient(self)

        self.get_logger().info(
            "ROS env: "
            + ", ".join(f"{key}={os.environ.get(key, '')}" for key in ROS_ENV_KEYS)
        )
        self.get_logger().info(f"RGB topic         = {args.rgb_topic}")
        self.get_logger().info(f"Depth topic       = {args.depth_topic}")
        self.get_logger().info(f"CameraInfo topic  = {args.camera_info_topic}")
        self.get_logger().info(f"Joint command mode= {args.joint_command_mode}")
        if args.joint_command_mode == "direct":
            self.get_logger().info(f"Joint state topic = {args.joint_state_topic}")
            self.get_logger().info(f"Joint command topic = {args.joint_command_topic}")
        self.get_logger().info(
            f"Center ROI        = {args.center_fraction * 100:.1f}% "
            f"of image, depth range={args.min_depth:.3f}~{args.max_depth:.3f} m"
        )
        self.get_logger().info(f"Camera joints deg = {list(args.camera_joints_deg)}")

        if args.skip_joint_command:
            self.get_logger().info("Skipping M0609 joint command; capturing immediately.")
            self.enable_capture()
        else:
            self.start_joint_timer = self.create_timer(0.5, self.start_joint_command)

    def start_joint_command(self) -> None:
        if self.args.joint_command_mode == "direct":
            self.start_direct_joint_command()
        else:
            self.start_pick_load_joint_command()

    def start_pick_load_joint_command(self) -> None:
        if self.arm_client is None:
            self.get_logger().error("Pick/load joint command mode is not initialized.")
            self.done = True
            return

        if self.command_wait_started_at is None:
            self.command_wait_started_at = time.monotonic()

        subscriber_count = self.arm_client.command_pub.get_subscription_count()
        wait_timeout = max(0.0, float(self.args.command_subscriber_timeout))
        if subscriber_count <= 0 and wait_timeout > 0.0:
            elapsed = time.monotonic() - self.command_wait_started_at
            if elapsed < wait_timeout:
                self.get_logger().warning(
                    "waiting for subscriber on "
                    f"{self.arm_client.command_topic} before joint command...",
                    throttle_duration_sec=1.0,
                )
                return

            self.get_logger().error(
                f"No subscriber on {self.arm_client.command_topic} after "
                f"{wait_timeout:.1f}s; joint command was not sent."
            )
            self.done = True
            return

        if self.start_joint_timer is not None:
            self.start_joint_timer.cancel()
            self.start_joint_timer = None

        self.get_logger().info(
            "Moving M0609 to camera pose "
            f"{list(self.args.camera_joints_deg)} deg..."
        )
        self.arm_client.send_arm_joints_deg(
            self.args.camera_joints_deg,
            on_done=self.on_joint_done,
            steps=self.args.joint_steps,
            repeat=self.args.command_repeat,
            period=self.args.command_period,
            result_timeout_sec=self.args.joint_timeout,
        )

    def start_direct_joint_command(self) -> None:
        if self.direct_joint_pub is None:
            self.get_logger().error("Direct joint command publisher is not initialized.")
            self.done = True
            return

        if self.command_wait_started_at is None:
            self.command_wait_started_at = time.monotonic()

        subscriber_count = self.direct_joint_pub.get_subscription_count()
        wait_timeout = max(0.0, float(self.args.command_subscriber_timeout))
        elapsed = time.monotonic() - self.command_wait_started_at
        missing = []
        if subscriber_count <= 0:
            missing.append(f"subscriber on {self.args.joint_command_topic}")
        if self.latest_joint_state is None:
            missing.append(f"message from {self.args.joint_state_topic}")

        if missing and wait_timeout > 0.0 and elapsed < wait_timeout:
            self.get_logger().warning(
                "waiting for " + ", ".join(missing) + " before direct joint command...",
                throttle_duration_sec=1.0,
            )
            return
        if missing:
            self.get_logger().error(
                f"Timed out after {wait_timeout:.1f}s waiting for "
                + ", ".join(missing)
            )
            self.done = True
            return

        try:
            self.prepare_direct_joint_target()
        except Exception as exc:
            self.get_logger().error(f"Failed to prepare direct joint command: {exc}")
            self.done = True
            return

        if self.start_joint_timer is not None:
            self.start_joint_timer.cancel()
            self.start_joint_timer = None

        self.direct_joint_started_at = time.monotonic()
        self.direct_joint_timer = self.create_timer(
            max(0.02, float(self.args.command_period)),
            self.publish_direct_joint_command,
        )
        self.get_logger().info(
            "Moving M0609 with direct JointState command to camera pose "
            f"{list(self.args.camera_joints_deg)} deg..."
        )
        self.publish_direct_joint_command()

    def prepare_direct_joint_target(self) -> None:
        if self.latest_joint_state is None:
            raise RuntimeError("latest joint state is not available")
        names = list(self.latest_joint_state.name)
        positions = list(self.latest_joint_state.position)
        if not names:
            raise RuntimeError("latest joint state has no joint names")
        if len(positions) < len(names):
            raise RuntimeError(
                f"latest joint state has {len(positions)} positions for {len(names)} names"
            )

        target_positions = positions[: len(names)]
        target_rad = np.deg2rad(np.asarray(self.args.camera_joints_deg, dtype=float))
        target_by_name = {}
        for joint_name, value_rad in zip(DEFAULT_ARM_JOINT_NAMES, target_rad):
            if joint_name not in names:
                raise RuntimeError(
                    f"{joint_name!r} is missing from {self.args.joint_state_topic}; "
                    f"names={names}"
                )
            target_positions[names.index(joint_name)] = float(value_rad)
            target_by_name[joint_name] = float(value_rad)

        self.direct_joint_names = names
        self.direct_joint_positions = target_positions
        self.direct_target_by_name = target_by_name

    def publish_direct_joint_command(self) -> None:
        if (
            self.direct_joint_pub is None
            or self.direct_joint_names is None
            or self.direct_joint_positions is None
        ):
            return

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.direct_joint_names
        msg.position = self.direct_joint_positions
        self.direct_joint_pub.publish(msg)

        max_error = self.direct_joint_max_error_rad()
        if max_error is not None:
            self.get_logger().info(
                f"direct joint max error = {np.rad2deg(max_error):.3f} deg",
                throttle_duration_sec=0.5,
            )
            if max_error <= np.deg2rad(float(self.args.joint_tolerance_deg)):
                self.finish_direct_joint_command(success=True)
                return

        if self.direct_joint_started_at is None:
            return
        elapsed = time.monotonic() - self.direct_joint_started_at
        if elapsed > max(0.1, float(self.args.joint_timeout)):
            self.get_logger().error(
                "Timed out waiting for direct joint command to reach target; "
                f"last max error={self._format_joint_error(max_error)}"
            )
            self.finish_direct_joint_command(success=False)

    def direct_joint_max_error_rad(self) -> float | None:
        if self.latest_joint_state is None or not self.direct_target_by_name:
            return None
        current = dict(zip(self.latest_joint_state.name, self.latest_joint_state.position))
        errors = []
        for joint_name, target_rad in self.direct_target_by_name.items():
            if joint_name not in current:
                return None
            delta = float(current[joint_name]) - float(target_rad)
            wrapped = np.arctan2(np.sin(delta), np.cos(delta))
            errors.append(abs(float(wrapped)))
        return max(errors) if errors else None

    def finish_direct_joint_command(self, success: bool) -> None:
        if self.direct_joint_timer is not None:
            self.direct_joint_timer.cancel()
            self.direct_joint_timer = None
        if not success:
            self.done = True
            return

        self.on_joint_done(
            PickLoadResult(
                success=True,
                state="direct_joint_done",
                status={},
                message="M0609 direct joint command completed.",
            )
        )

    @staticmethod
    def _format_joint_error(error_rad: float | None) -> str:
        if error_rad is None:
            return "N/A"
        return f"{np.rad2deg(error_rad):.3f} deg"

    def on_joint_done(self, result: PickLoadResult) -> None:
        if not result.success:
            self.get_logger().error(
                f"M0609 camera-pose joint command failed: {result.message}"
            )
            self.done = True
            return

        settle_sec = max(0.0, float(self.args.post_joint_settle_sec))
        self.get_logger().info(
            f"M0609 camera-pose joint command completed; settling {settle_sec:.2f}s."
        )
        if settle_sec <= 0.0:
            self.enable_capture()
        else:
            self.post_joint_settle_timer = self.create_timer(
                settle_sec,
                self.enable_capture,
            )

    def enable_capture(self) -> None:
        if self.post_joint_settle_timer is not None:
            self.post_joint_settle_timer.cancel()
            self.post_joint_settle_timer = None
        if self.capture_enabled:
            return

        self.latest_rgb = None
        self.latest_depth_m = None
        self.latest_depth_encoding = ""
        self.capture_enabled = True
        self.vision_timeout_timer = self.create_timer(
            max(0.1, float(self.args.vision_timeout)),
            self.on_timeout,
        )
        self.get_logger().info("Capturing RGB/depth for center ROI stats...")

    def joint_state_callback(self, msg: JointState) -> None:
        self.latest_joint_state = msg

    def rgb_callback(self, msg: Image) -> None:
        self.latest_rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        self.try_print_stats()

    def depth_callback(self, msg: Image) -> None:
        depth_raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        self.latest_depth_m = depth_to_meters(depth_raw, msg.encoding)
        self.latest_depth_encoding = msg.encoding
        self.try_print_stats()

    def camera_info_callback(self, msg: CameraInfo) -> None:
        self.latest_camera_info = msg
        self.try_print_stats()

    def try_print_stats(self) -> None:
        if not self.capture_enabled:
            return
        if self.printed_once and not self.args.continuous:
            return
        if self.latest_rgb is None or self.latest_depth_m is None:
            return

        stats = calculate_roi_stats(
            rgb=self.latest_rgb,
            depth_m=self.latest_depth_m,
            center_fraction=self.args.center_fraction,
            min_depth_m=self.args.min_depth,
            max_depth_m=self.args.max_depth,
            camera_info=self.latest_camera_info,
        )
        if stats is None:
            self.get_logger().warning(
                "No valid center ROI depth pixels yet.",
                throttle_duration_sec=1.0,
            )
            return

        x0, y0, x1, y1 = stats.roi
        depth_shape = self.latest_depth_m.shape[:2]
        self.get_logger().info(
            "\n"
            "========== center ROI depth stats ==========\n"
            f"depth image shape      : h={depth_shape[0]}, w={depth_shape[1]}, "
            f"encoding={self.latest_depth_encoding}\n"
            f"roi pixel bounds       : x=[{x0}, {x1}), y=[{y0}, {y1})\n"
            f"valid depth pixels     : {stats.valid_count} / {stats.total_count}\n"
            f"depth mean/min/max [m] : {stats.depth_mean_m:.4f} / "
            f"{stats.depth_min_m:.4f} / {stats.depth_max_m:.4f}\n"
            f"rgb mean [R,G,B]       : {self._format_optional_tuple(stats.rgb_mean)}\n"
            f"camera xyz mean [m]    : "
            f"{self._format_optional_tuple(stats.camera_xyz_mean_m)}\n"
            "============================================"
        )

        self.printed_once = True
        if self.vision_timeout_timer is not None:
            self.vision_timeout_timer.cancel()
            self.vision_timeout_timer = None
        if not self.args.continuous:
            self.done = True

    def on_timeout(self) -> None:
        missing = []
        if self.latest_rgb is None:
            missing.append(self.args.rgb_topic)
        if self.latest_depth_m is None:
            missing.append(self.args.depth_topic)
        if missing:
            self.get_logger().error(
                "Timed out waiting for: " + ", ".join(missing)
            )
        else:
            self.get_logger().error("Timed out before a valid center ROI was found.")
        self.done = True

    @staticmethod
    def _format_optional_tuple(values: tuple[float, ...] | None) -> str:
        if values is None:
            return "N/A"
        return "[" + ", ".join(f"{value:.4f}" for value in values) + "]"


def main() -> None:
    args = parse_args()
    if not rclpy.ok():
        rclpy.init()

    node = CenterDepthStatsNode(args)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        if rclpy.ok():
            node.get_logger().warning("main_vision_test1 interrupted by user.")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
