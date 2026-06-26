#!/usr/bin/env python3
"""RGB/depth snapshot and pointcloud generation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable

import cv2
import numpy as np
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header


DEFAULT_RGB_TOPIC = "/rgb"
DEFAULT_DEPTH_TOPIC = "/depth"
DEFAULT_CAMERA_INFO_TOPIC = "/camera_info"
DEFAULT_POINTCLOUD_TOPIC = "/vision_test/pointcloud"
DEFAULT_OUTPUT_DIR = "captures"


@dataclass
class VisionSnapshotResult:
    success: bool
    message: str
    rgb_path: str | None = None
    depth_npy_path: str | None = None
    depth_png_path: str | None = None
    pointcloud_ply_path: str | None = None
    point_count: int = 0
    frame_id: str = ""


VisionSnapshotCallback = Callable[[VisionSnapshotResult], None]


class VisionSnapshotClient:
    """Capture one RGB/depth pair and convert depth into a pointcloud."""

    def __init__(
        self,
        node: Node,
        rgb_topic: str = DEFAULT_RGB_TOPIC,
        depth_topic: str = DEFAULT_DEPTH_TOPIC,
        camera_info_topic: str = DEFAULT_CAMERA_INFO_TOPIC,
        pointcloud_topic: str = DEFAULT_POINTCLOUD_TOPIC,
    ) -> None:
        self.node = node
        self.rgb_topic = rgb_topic
        self.depth_topic = depth_topic
        self.camera_info_topic = camera_info_topic
        self.pointcloud_topic = pointcloud_topic

        self.bridge = CvBridge()
        self.rgb_msg: Image | None = None
        self.depth_msg: Image | None = None
        self.camera_info_msg: CameraInfo | None = None

        self.capture_active = False
        self.capture_done = False
        self.output_dir = Path(DEFAULT_OUTPUT_DIR)
        self.sample_stride = 2
        self.min_depth_m = 0.05
        self.max_depth_m = 10.0
        self.callback: VisionSnapshotCallback | None = None
        self.timeout_timer = None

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
        self.camera_info_sub = node.create_subscription(
            CameraInfo,
            camera_info_topic,
            self._camera_info_callback,
            qos_profile_sensor_data,
        )
        self.pointcloud_pub = node.create_publisher(PointCloud2, pointcloud_topic, 10)

        node.get_logger().info(f"vision RGB topic         = {rgb_topic}")
        node.get_logger().info(f"vision depth topic       = {depth_topic}")
        node.get_logger().info(f"vision camera info topic = {camera_info_topic}")
        node.get_logger().info(f"vision pointcloud topic  = {pointcloud_topic}")

    def start_capture(
        self,
        output_dir: str | Path = DEFAULT_OUTPUT_DIR,
        on_done: VisionSnapshotCallback | None = None,
        timeout_sec: float = 10.0,
        sample_stride: int = 2,
        min_depth_m: float = 0.05,
        max_depth_m: float = 10.0,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sample_stride = max(1, int(sample_stride))
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.callback = on_done
        self.capture_active = True
        self.capture_done = False
        self.rgb_msg = None
        self.depth_msg = None
        self.camera_info_msg = None
        self._cancel_timeout_timer()
        self.timeout_timer = self.node.create_timer(
            max(0.1, float(timeout_sec)),
            self._handle_timeout,
        )
        self.node.get_logger().info("waiting for RGB/depth/camera_info snapshot...")

    def _rgb_callback(self, msg: Image) -> None:
        self.rgb_msg = msg
        self._try_capture()

    def _depth_callback(self, msg: Image) -> None:
        self.depth_msg = msg
        self._try_capture()

    def _camera_info_callback(self, msg: CameraInfo) -> None:
        self.camera_info_msg = msg
        self._try_capture()

    def _try_capture(self) -> None:
        if not self.capture_active or self.capture_done:
            return
        if self.rgb_msg is None or self.depth_msg is None or self.camera_info_msg is None:
            return

        try:
            result = self._write_snapshot(
                self.rgb_msg,
                self.depth_msg,
                self.camera_info_msg,
            )
        except Exception as exc:
            result = VisionSnapshotResult(
                success=False,
                message=f"vision snapshot failed: {exc}",
            )
        self._finish(result)

    def _write_snapshot(
        self,
        rgb_msg: Image,
        depth_msg: Image,
        camera_info: CameraInfo,
    ) -> VisionSnapshotResult:
        rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="bgr8")
        depth_raw = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        depth_m = self._depth_to_meters(depth_raw, depth_msg.encoding)

        stamp = time.strftime("%Y%m%d_%H%M%S")
        rgb_path = self.output_dir / f"rgb_{stamp}.png"
        depth_npy_path = self.output_dir / f"depth_{stamp}.npy"
        depth_png_path = self.output_dir / f"depth_{stamp}.png"
        pointcloud_ply_path = self.output_dir / f"pointcloud_{stamp}.ply"

        cv2.imwrite(str(rgb_path), rgb)
        np.save(depth_npy_path, depth_m)
        cv2.imwrite(str(depth_png_path), self._depth_preview(depth_m))

        points = self._depth_to_points(depth_m, camera_info)
        self._write_ply(pointcloud_ply_path, points)
        self._publish_pointcloud(points, depth_msg.header.frame_id)

        return VisionSnapshotResult(
            success=True,
            message="vision snapshot completed.",
            rgb_path=str(rgb_path),
            depth_npy_path=str(depth_npy_path),
            depth_png_path=str(depth_png_path),
            pointcloud_ply_path=str(pointcloud_ply_path),
            point_count=int(points.shape[0]),
            frame_id=depth_msg.header.frame_id,
        )

    def _depth_to_meters(self, depth_raw, encoding: str) -> np.ndarray:
        depth = np.asarray(depth_raw)
        if depth.ndim == 3:
            depth = depth[:, :, 0]
        if encoding == "16UC1":
            return depth.astype(np.float32) / 1000.0
        return depth.astype(np.float32)

    def _depth_preview(self, depth_m: np.ndarray) -> np.ndarray:
        valid = depth_m[np.isfinite(depth_m)]
        valid = valid[(valid > self.min_depth_m) & (valid < self.max_depth_m)]
        if valid.size == 0:
            return np.zeros(depth_m.shape[:2], dtype=np.uint8)
        low = float(np.percentile(valid, 1))
        high = float(np.percentile(valid, 99))
        if high <= low:
            high = low + 1.0
        preview = np.clip((depth_m - low) / (high - low), 0.0, 1.0)
        preview[~np.isfinite(preview)] = 0.0
        return (preview * 255.0).astype(np.uint8)

    def _depth_to_points(self, depth_m: np.ndarray, camera_info: CameraInfo) -> np.ndarray:
        height, width = depth_m.shape[:2]
        k = np.array(camera_info.k, dtype=np.float64).reshape(3, 3)
        fx = float(k[0, 0])
        fy = float(k[1, 1])
        cx = float(k[0, 2])
        cy = float(k[1, 2])

        if camera_info.width and camera_info.width != width:
            scale_x = float(width) / float(camera_info.width)
            fx *= scale_x
            cx *= scale_x
        if camera_info.height and camera_info.height != height:
            scale_y = float(height) / float(camera_info.height)
            fy *= scale_y
            cy *= scale_y

        ys, xs = np.mgrid[0:height:self.sample_stride, 0:width:self.sample_stride]
        zs = depth_m[ys, xs]
        mask = (
            np.isfinite(zs)
            & (zs > self.min_depth_m)
            & (zs < self.max_depth_m)
        )
        xs = xs[mask].astype(np.float32)
        ys = ys[mask].astype(np.float32)
        zs = zs[mask].astype(np.float32)
        if zs.size == 0:
            return np.empty((0, 3), dtype=np.float32)

        points_x = (xs - cx) * zs / fx
        points_y = (ys - cy) * zs / fy
        return np.column_stack((points_x, points_y, zs)).astype(np.float32)

    def _write_ply(self, path: Path, points: np.ndarray) -> None:
        with path.open("w", encoding="ascii") as file:
            file.write("ply\n")
            file.write("format ascii 1.0\n")
            file.write(f"element vertex {points.shape[0]}\n")
            file.write("property float x\n")
            file.write("property float y\n")
            file.write("property float z\n")
            file.write("end_header\n")
            for x, y, z in points:
                file.write(f"{x:.6f} {y:.6f} {z:.6f}\n")

    def _publish_pointcloud(self, points: np.ndarray, frame_id: str) -> None:
        header = Header()
        header.stamp = self.node.get_clock().now().to_msg()
        header.frame_id = frame_id
        msg = point_cloud2.create_cloud_xyz32(header, points.tolist())
        self.pointcloud_pub.publish(msg)

    def _handle_timeout(self) -> None:
        missing = []
        if self.rgb_msg is None:
            missing.append(self.rgb_topic)
        if self.depth_msg is None:
            missing.append(self.depth_topic)
        if self.camera_info_msg is None:
            missing.append(self.camera_info_topic)
        self._finish(
            VisionSnapshotResult(
                success=False,
                message=f"timed out waiting for vision topics: {', '.join(missing)}",
            )
        )

    def _finish(self, result: VisionSnapshotResult) -> None:
        if self.capture_done:
            return
        self.capture_done = True
        self.capture_active = False
        self._cancel_timeout_timer()

        if result.success:
            self.node.get_logger().info(
                f"{result.message} rgb={result.rgb_path}, "
                f"depth={result.depth_npy_path}, pointcloud={result.pointcloud_ply_path}, "
                f"points={result.point_count}"
            )
        else:
            self.node.get_logger().error(result.message)

        if self.callback is not None:
            callback = self.callback
            self.callback = None
            callback(result)

    def _cancel_timeout_timer(self) -> None:
        if self.timeout_timer is not None:
            self.timeout_timer.cancel()
            self.timeout_timer = None
