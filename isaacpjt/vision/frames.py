#!/usr/bin/env python3
"""TF helpers for camera/world coordinate lookup."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import time
from typing import Sequence

import numpy as np


def set_ros_environment_defaults() -> None:
    """Keep standalone vision tools on the same ROS graph as Isaac/Nav2."""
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
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener


DEFAULT_CAMERA_INFO_TOPIC = "/camera_info"
DEFAULT_RGB_TOPIC = "/rgb"
DEFAULT_DEPTH_TOPIC = "/depth"
DEFAULT_AMR_ODOM_TOPIC = "/chassis/odom"
DEFAULT_WORLD_FRAME = "world"
DEFAULT_CAMERA_FRAME = "Camera"
DEFAULT_END_EFFECTOR_FRAME = "link_6"
DEFAULT_AMR_FRAME = "base_link"


@dataclass(frozen=True)
class FrameTransform:
    """Transform that maps points from source_frame into target_frame."""

    target_frame: str
    source_frame: str
    stamp_sec: float
    translation_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]

    @classmethod
    def from_msg(cls, msg) -> "FrameTransform":
        transform = msg.transform
        return cls(
            target_frame=msg.header.frame_id,
            source_frame=msg.child_frame_id,
            stamp_sec=float(msg.header.stamp.sec)
            + float(msg.header.stamp.nanosec) * 1e-9,
            translation_m=(
                float(transform.translation.x),
                float(transform.translation.y),
                float(transform.translation.z),
            ),
            quaternion_xyzw=(
                float(transform.rotation.x),
                float(transform.rotation.y),
                float(transform.rotation.z),
                float(transform.rotation.w),
            ),
        )

    @property
    def rotation_matrix(self) -> np.ndarray:
        return quaternion_xyzw_to_matrix(self.quaternion_xyzw)

    @property
    def matrix(self) -> np.ndarray:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = self.rotation_matrix
        matrix[:3, 3] = np.asarray(self.translation_m, dtype=np.float64)
        return matrix

    @property
    def rpy_rad(self) -> tuple[float, float, float]:
        return matrix_to_rpy(self.rotation_matrix)

    @property
    def rpy_deg(self) -> tuple[float, float, float]:
        return tuple(math.degrees(value) for value in self.rpy_rad)

    def transform_point(self, point_source: Sequence[float]) -> np.ndarray:
        """Return a source-frame point expressed in target_frame."""
        point = np.asarray(point_source, dtype=np.float64).reshape(3)
        return self.rotation_matrix @ point + np.asarray(self.translation_m)

    def inverse_transform_point(self, point_target: Sequence[float]) -> np.ndarray:
        """Return a target-frame point expressed in source_frame."""
        point = np.asarray(point_target, dtype=np.float64).reshape(3)
        return self.rotation_matrix.T @ (point - np.asarray(self.translation_m))

    def xyz_rpy_deg(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return self.translation_m, self.rpy_deg


@dataclass(frozen=True)
class NamedFramePose:
    """A pose lookup result for a named robot/camera frame."""

    name: str
    frame_id: str
    pose: FrameTransform | None
    error: str | None = None

    @property
    def available(self) -> bool:
        return self.pose is not None


class VisionFrameClient:
    """Read camera frame information and TF transforms for vision code."""

    def __init__(
        self,
        node: Node,
        camera_info_topic: str = DEFAULT_CAMERA_INFO_TOPIC,
        rgb_topic: str = DEFAULT_RGB_TOPIC,
        depth_topic: str = DEFAULT_DEPTH_TOPIC,
        amr_odom_topic: str = DEFAULT_AMR_ODOM_TOPIC,
    ) -> None:
        self.node = node
        self.camera_info_topic = camera_info_topic
        self.rgb_topic = rgb_topic
        self.depth_topic = depth_topic
        self.amr_odom_topic = amr_odom_topic
        self.latest_camera_info: CameraInfo | None = None
        self.latest_rgb: Image | None = None
        self.latest_depth: Image | None = None
        self.latest_amr_odom: Odometry | None = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, node)
        self.camera_info_sub = node.create_subscription(
            CameraInfo,
            camera_info_topic,
            self._camera_info_callback,
            qos_profile_sensor_data,
        )
        self.rgb_sub = node.create_subscription(
            Image,
            rgb_topic,
            self._rgb_callback,
            qos_profile_sensor_data,
        )
        self.depth_sub = node.create_subscription(
            Image,
            depth_topic,
            self._depth_callback,
            qos_profile_sensor_data,
        )
        self.amr_odom_sub = node.create_subscription(
            Odometry,
            amr_odom_topic,
            self._amr_odom_callback,
            10,
        )

    def _camera_info_callback(self, msg: CameraInfo) -> None:
        self.latest_camera_info = msg

    def _rgb_callback(self, msg: Image) -> None:
        self.latest_rgb = msg

    def _depth_callback(self, msg: Image) -> None:
        self.latest_depth = msg

    def _amr_odom_callback(self, msg: Odometry) -> None:
        self.latest_amr_odom = msg

    def get_camera_frame(self, fallback: str = DEFAULT_CAMERA_FRAME) -> str:
        if self.latest_camera_info is not None and self.latest_camera_info.header.frame_id:
            return self.latest_camera_info.header.frame_id
        return fallback

    def get_rgb_frame(self, fallback: str | None = None) -> str:
        if self.latest_rgb is not None and self.latest_rgb.header.frame_id:
            return self.latest_rgb.header.frame_id
        return self.get_camera_frame(fallback or DEFAULT_CAMERA_FRAME)

    def get_depth_frame(self, fallback: str | None = None) -> str:
        if self.latest_depth is not None and self.latest_depth.header.frame_id:
            return self.latest_depth.header.frame_id
        return self.get_camera_frame(fallback or DEFAULT_CAMERA_FRAME)

    def get_amr_frame(self, fallback: str = DEFAULT_AMR_FRAME) -> str:
        if self.latest_amr_odom is not None and self.latest_amr_odom.child_frame_id:
            return self.latest_amr_odom.child_frame_id
        return fallback

    def lookup_transform(
        self,
        target_frame: str = DEFAULT_WORLD_FRAME,
        source_frame: str | None = None,
        timeout_sec: float = 0.2,
    ) -> FrameTransform:
        source = source_frame or self.get_camera_frame()
        msg = self.tf_buffer.lookup_transform(
            target_frame,
            source,
            Time(),
            timeout=Duration(seconds=float(timeout_sec)),
        )
        return FrameTransform.from_msg(msg)

    def lookup_frame_pose(
        self,
        frame_id: str,
        world_frame: str = DEFAULT_WORLD_FRAME,
        timeout_sec: float = 0.2,
    ) -> FrameTransform:
        return self.lookup_transform(
            target_frame=world_frame,
            source_frame=frame_id,
            timeout_sec=timeout_sec,
        )

    def get_camera_pose_in_world(
        self,
        world_frame: str = DEFAULT_WORLD_FRAME,
        camera_frame: str | None = None,
        timeout_sec: float = 0.2,
    ) -> FrameTransform:
        return self.lookup_transform(
            target_frame=world_frame,
            source_frame=camera_frame,
            timeout_sec=timeout_sec,
        )

    def get_camera_xyz_rpy_deg(
        self,
        world_frame: str = DEFAULT_WORLD_FRAME,
        camera_frame: str | None = None,
        timeout_sec: float = 0.2,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return self.get_camera_pose_in_world(
            world_frame=world_frame,
            camera_frame=camera_frame,
            timeout_sec=timeout_sec,
        ).xyz_rpy_deg()

    def get_end_effector_pose_in_world(
        self,
        world_frame: str = DEFAULT_WORLD_FRAME,
        end_effector_frame: str = DEFAULT_END_EFFECTOR_FRAME,
        timeout_sec: float = 0.2,
    ) -> FrameTransform:
        return self.lookup_frame_pose(
            frame_id=end_effector_frame,
            world_frame=world_frame,
            timeout_sec=timeout_sec,
        )

    def get_end_effector_xyz_rpy_deg(
        self,
        world_frame: str = DEFAULT_WORLD_FRAME,
        end_effector_frame: str = DEFAULT_END_EFFECTOR_FRAME,
        timeout_sec: float = 0.2,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return self.get_end_effector_pose_in_world(
            world_frame=world_frame,
            end_effector_frame=end_effector_frame,
            timeout_sec=timeout_sec,
        ).xyz_rpy_deg()

    def get_rgb_camera_pose_in_world(
        self,
        world_frame: str = DEFAULT_WORLD_FRAME,
        rgb_frame: str | None = None,
        timeout_sec: float = 0.2,
    ) -> FrameTransform:
        return self.lookup_frame_pose(
            frame_id=rgb_frame or self.get_rgb_frame(),
            world_frame=world_frame,
            timeout_sec=timeout_sec,
        )

    def get_depth_camera_pose_in_world(
        self,
        world_frame: str = DEFAULT_WORLD_FRAME,
        depth_frame: str | None = None,
        timeout_sec: float = 0.2,
    ) -> FrameTransform:
        return self.lookup_frame_pose(
            frame_id=depth_frame or self.get_depth_frame(),
            world_frame=world_frame,
            timeout_sec=timeout_sec,
        )

    def get_amr_pose_in_world(
        self,
        world_frame: str = DEFAULT_WORLD_FRAME,
        amr_frame: str | None = None,
        timeout_sec: float = 0.2,
    ) -> FrameTransform:
        return self.lookup_frame_pose(
            frame_id=amr_frame or self.get_amr_frame(),
            world_frame=world_frame,
            timeout_sec=timeout_sec,
        )

    def get_named_poses(
        self,
        world_frame: str = DEFAULT_WORLD_FRAME,
        end_effector_frame: str = DEFAULT_END_EFFECTOR_FRAME,
        rgb_frame: str | None = None,
        depth_frame: str | None = None,
        amr_frame: str | None = None,
        timeout_sec: float = 0.2,
    ) -> dict[str, NamedFramePose]:
        """Return EE, RGB camera, depth camera, and AMR poses in world_frame."""
        targets = {
            "end_effector": end_effector_frame,
            "camera_rgb": rgb_frame or self.get_rgb_frame(),
            "camera_depth": depth_frame or self.get_depth_frame(),
            "amr": amr_frame or self.get_amr_frame(),
        }
        results: dict[str, NamedFramePose] = {}
        for name, frame_id in targets.items():
            try:
                pose = self.lookup_frame_pose(
                    frame_id=frame_id,
                    world_frame=world_frame,
                    timeout_sec=timeout_sec,
                )
                results[name] = NamedFramePose(name=name, frame_id=frame_id, pose=pose)
            except TransformException as exc:
                results[name] = NamedFramePose(
                    name=name,
                    frame_id=frame_id,
                    pose=None,
                    error=str(exc),
                )
        return results

    def camera_to_world_point(
        self,
        point_camera: Sequence[float],
        world_frame: str = DEFAULT_WORLD_FRAME,
        camera_frame: str | None = None,
        timeout_sec: float = 0.2,
    ) -> np.ndarray:
        transform = self.get_camera_pose_in_world(
            world_frame=world_frame,
            camera_frame=camera_frame,
            timeout_sec=timeout_sec,
        )
        return transform.transform_point(point_camera)

    def world_to_camera_point(
        self,
        point_world: Sequence[float],
        world_frame: str = DEFAULT_WORLD_FRAME,
        camera_frame: str | None = None,
        timeout_sec: float = 0.2,
    ) -> np.ndarray:
        transform = self.get_camera_pose_in_world(
            world_frame=world_frame,
            camera_frame=camera_frame,
            timeout_sec=timeout_sec,
        )
        return transform.inverse_transform_point(point_world)


def quaternion_xyzw_to_matrix(
    quaternion_xyzw: Sequence[float],
) -> np.ndarray:
    x, y, z, w = np.asarray(quaternion_xyzw, dtype=np.float64).reshape(4)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 0.0:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm

    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_rpy(matrix: np.ndarray) -> tuple[float, float, float]:
    rot = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    sy = math.sqrt(rot[0, 0] * rot[0, 0] + rot[1, 0] * rot[1, 0])
    singular = sy < 1e-9

    if not singular:
        roll = math.atan2(rot[2, 1], rot[2, 2])
        pitch = math.atan2(-rot[2, 0], sy)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
    else:
        roll = math.atan2(-rot[1, 2], rot[1, 1])
        pitch = math.atan2(-rot[2, 0], sy)
        yaw = 0.0
    return roll, pitch, yaw


def scale_camera_matrix_to_image(
    camera_info: CameraInfo,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    k = np.array(camera_info.k, dtype=np.float64).reshape(3, 3)
    fx = float(k[0, 0])
    fy = float(k[1, 1])
    cx = float(k[0, 2])
    cy = float(k[1, 2])

    if camera_info.width and int(camera_info.width) != int(image_width):
        scale_x = float(image_width) / float(camera_info.width)
        fx *= scale_x
        cx *= scale_x
    if camera_info.height and int(camera_info.height) != int(image_height):
        scale_y = float(image_height) / float(camera_info.height)
        fy *= scale_y
        cy *= scale_y
    return fx, fy, cx, cy


def pixel_to_camera_ray(
    uv: Sequence[float],
    camera_info: CameraInfo,
    image_width: int,
    image_height: int,
    camera_ray_convention: str = "ros-optical",
) -> np.ndarray:
    fx, fy, cx, cy = scale_camera_matrix_to_image(camera_info, image_width, image_height)
    u, v = np.asarray(uv, dtype=np.float64).reshape(2)
    x = (u - cx) / fx
    y = (v - cy) / fy
    convention = str(camera_ray_convention or "ros-optical").strip().lower()
    if convention in ("ros", "ros-optical", "opencv"):
        return np.array([x, y, 1.0], dtype=np.float64)
    if convention in ("isaac", "isaac-usd", "usd"):
        return np.array([x, -y, -1.0], dtype=np.float64)
    if convention in (
        "isaac-y-forward",
        "isaac-camera",
        "camera-y-forward",
        "y-forward",
    ):
        return np.array([x, 1.0, y], dtype=np.float64)
    raise ValueError(
        "Unsupported camera_ray_convention="
        f"{camera_ray_convention!r}; use 'ros-optical', 'isaac-usd', "
        "or 'isaac-y-forward'."
    )


def pixel_to_world_on_z_plane(
    uv: Sequence[float],
    camera_info: CameraInfo,
    camera_pose_world: FrameTransform,
    world_z_m: float,
    image_width: int,
    image_height: int,
    camera_ray_convention: str = "ros-optical",
) -> np.ndarray:
    """Intersect an image pixel ray with a constant world-z plane."""
    ray_camera = pixel_to_camera_ray(
        uv,
        camera_info,
        image_width,
        image_height,
        camera_ray_convention=camera_ray_convention,
    )
    ray_world = camera_pose_world.rotation_matrix @ ray_camera
    origin_world = np.asarray(camera_pose_world.translation_m, dtype=np.float64)

    if abs(float(ray_world[2])) < 1e-9:
        raise RuntimeError("camera ray is parallel to the requested world-z plane")

    scale = (float(world_z_m) - float(origin_world[2])) / float(ray_world[2])
    if scale < 0.0:
        raise RuntimeError(
            "world-z plane is behind the camera ray; check camera frame convention "
            f"or target z. scale={scale:.6f}"
        )

    point_world = origin_world + scale * ray_world
    point_world[2] = float(world_z_m)
    return point_world


def format_vec(values: Sequence[float]) -> str:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return "[" + ", ".join(f"{value:.6f}" for value in arr) + "]"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-frame", default=DEFAULT_WORLD_FRAME)
    parser.add_argument("--camera-frame", default=None)
    parser.add_argument("--rgb-frame", default=None)
    parser.add_argument("--depth-frame", default=None)
    parser.add_argument("--end-effector-frame", default=DEFAULT_END_EFFECTOR_FRAME)
    parser.add_argument("--amr-frame", default=None)
    parser.add_argument("--camera-info-topic", default=DEFAULT_CAMERA_INFO_TOPIC)
    parser.add_argument("--rgb-topic", default=DEFAULT_RGB_TOPIC)
    parser.add_argument("--depth-topic", default=DEFAULT_DEPTH_TOPIC)
    parser.add_argument("--amr-odom-topic", default=DEFAULT_AMR_ODOM_TOPIC)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--lookup-timeout", type=float, default=0.2)
    parser.add_argument("--warmup-sec", type=float, default=2.0)
    parser.add_argument("--point-camera", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--point-world", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--print-matrix", action="store_true")
    return parser.parse_args(remove_ros_args()[1:])


def print_pose_result(result: NamedFramePose, print_matrix: bool = False) -> None:
    print(f"{result.name}:")
    print(f"  frame             : {result.frame_id}")
    if result.pose is None:
        print(f"  unavailable       : {result.error}")
        return

    pose = result.pose
    print(f"  target/world frame: {pose.target_frame}")
    print(f"  stamp [sec]       : {pose.stamp_sec:.9f}")
    print(f"  translation [m]   : {format_vec(pose.translation_m)}")
    print(f"  quaternion xyzw   : {format_vec(pose.quaternion_xyzw)}")
    print(f"  rpy [deg]         : {format_vec(pose.rpy_deg)}")
    if print_matrix:
        matrix_text = np.array2string(pose.matrix, precision=6, suppress_small=True)
        print("  matrix target_from_source:")
        for line in matrix_text.splitlines():
            print(f"    {line}")


def main() -> int:
    args = parse_args()
    if not rclpy.ok():
        rclpy.init()

    node = Node("vision_frame_query")
    client = VisionFrameClient(
        node,
        camera_info_topic=args.camera_info_topic,
        rgb_topic=args.rgb_topic,
        depth_topic=args.depth_topic,
        amr_odom_topic=args.amr_odom_topic,
    )
    deadline = time.monotonic() + max(0.1, float(args.timeout))
    warmup_deadline = min(
        deadline,
        time.monotonic() + max(0.0, float(args.warmup_sec)),
    )
    pose_results: dict[str, NamedFramePose] = {}

    try:
        while rclpy.ok() and time.monotonic() < warmup_deadline:
            rclpy.spin_once(node, timeout_sec=0.1)

        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            pose_results = client.get_named_poses(
                world_frame=args.world_frame,
                end_effector_frame=args.end_effector_frame,
                rgb_frame=args.rgb_frame or args.camera_frame,
                depth_frame=args.depth_frame or args.camera_frame,
                amr_frame=args.amr_frame,
                timeout_sec=max(0.01, float(args.lookup_timeout)),
            )
            if pose_results and all(result.available for result in pose_results.values()):
                break

        if not pose_results:
            print("failed to lookup frame poses: no TF results were collected")
            return 1

        print(f"world frame: {args.world_frame}")
        for name in ("end_effector", "camera_rgb", "camera_depth", "amr"):
            print_pose_result(pose_results[name], print_matrix=args.print_matrix)

        camera_transform = pose_results["camera_depth"].pose or pose_results["camera_rgb"].pose
        if args.point_camera is not None and camera_transform is not None:
            point_world = camera_transform.transform_point(args.point_camera)
            print(
                f"point camera -> {camera_transform.target_frame}: "
                f"{format_vec(args.point_camera)} -> {format_vec(point_world)}"
            )
        if args.point_world is not None and camera_transform is not None:
            point_camera = camera_transform.inverse_transform_point(args.point_world)
            print(
                f"point {camera_transform.target_frame} -> camera: "
                f"{format_vec(args.point_world)} -> {format_vec(point_camera)}"
            )

        if not all(result.available for result in pose_results.values()):
            return 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
