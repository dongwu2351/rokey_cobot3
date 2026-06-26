#!/usr/bin/env python3
"""One-shot YOLOE segmentation picking planner.

The script captures only the inputs needed for the current run:
- --image uses a local image and does not subscribe to the ROS RGB topic.
- --reuse-result-json reuses a previous segmentation result and skips YOLOE.
- otherwise one RGB frame is captured, YOLOE runs once, and the node exits.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Sequence

import cv2
import numpy as np


def set_ros_environment_defaults() -> None:
    os.environ.setdefault("ROS_DOMAIN_ID", "0")
    os.environ.setdefault("ROS_LOCALHOST_ONLY", "0")
    os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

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
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from vision.frames import (
    DEFAULT_AMR_FRAME,
    DEFAULT_CAMERA_FRAME,
    DEFAULT_CAMERA_INFO_TOPIC,
    DEFAULT_END_EFFECTOR_FRAME,
    DEFAULT_RGB_TOPIC,
    DEFAULT_WORLD_FRAME,
    FrameTransform,
    format_vec,
    pixel_to_world_on_z_plane,
)
from vision.vlm import (
    DEFAULT_YOLOE_SEG_MODEL,
    SegmentationDetection,
    YoloeSegmentationClient,
    normalize_yoloe_class_prompt,
)


DEFAULT_TARGET_Z_M = 0.022
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "vision" / "vlm_test"
DEFAULT_D455I_RGB_WIDTH = 1280
DEFAULT_D455I_RGB_HEIGHT = 800
DEFAULT_D455I_RGB_HFOV_DEG = 90.0
DEFAULT_D455I_RGB_VFOV_DEG = 65.0
M0609_COMMAND_FRAMES = {"world", "odom", "map", "robot_local", "base", "base_link"}


@dataclass(frozen=True)
class HorizontalGraspLine:
    start_uv: tuple[float, float]
    end_uv: tuple[float, float]
    center_uv: tuple[float, float]
    length_px: float
    start_world_xyz: np.ndarray
    end_world_xyz: np.ndarray
    center_world_xyz: np.ndarray
    yaw_world_deg: float


@dataclass(frozen=True)
class CoordinateReference:
    input_xyz: np.ndarray
    input_frame: str
    aligned_xyz: np.ndarray
    aligned_frame: str
    object_error_xyz_m: np.ndarray
    object_error_total_m: float
    grasp_error_xyz_m: np.ndarray
    grasp_error_total_m: float


@dataclass(frozen=True)
class PickingPlan:
    detection: SegmentationDetection
    image_size_wh: tuple[int, int]
    image_center_uv: tuple[float, float]
    object_center_uv: tuple[float, float]
    pixel_error_uv: tuple[float, float]
    normalized_error_uv: tuple[float, float]
    centered: bool
    object_world_xyz: np.ndarray
    camera_center_world_xyz: np.ndarray
    suggested_camera_shift_world_xy_m: np.ndarray
    grasp_line: HorizontalGraspLine
    reference: CoordinateReference | None


class OneShotCameraClient:
    """Minimal CameraInfo/TF/RGB reader for one-shot VLM picking."""

    def __init__(
        self,
        node: Node,
        camera_info_topic: str,
        rgb_topic: str,
        subscribe_rgb: bool,
    ) -> None:
        self.node = node
        self.camera_info_topic = camera_info_topic
        self.rgb_topic = rgb_topic
        self.latest_camera_info: CameraInfo | None = None
        self.camera_info_source = ""
        self._fallback_camera_info_logged = False
        self.latest_rgb: Image | None = None
        self.bridge = CvBridge()

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, node)
        self.camera_info_sub = node.create_subscription(
            CameraInfo,
            camera_info_topic,
            self._camera_info_callback,
            qos_profile_sensor_data,
        )
        self.rgb_sub = None
        if subscribe_rgb:
            self.rgb_sub = node.create_subscription(
                Image,
                rgb_topic,
                self._rgb_callback,
                qos_profile_sensor_data,
            )

    def _camera_info_callback(self, msg: CameraInfo) -> None:
        self.latest_camera_info = msg
        self.camera_info_source = f"topic:{self.camera_info_topic}"

    def _rgb_callback(self, msg: Image) -> None:
        if self.latest_rgb is None:
            self.latest_rgb = msg

    def set_fallback_camera_info(self, msg: CameraInfo, source: str) -> None:
        self.latest_camera_info = msg
        self.camera_info_source = source

    def get_camera_frame(self, fallback: str = DEFAULT_CAMERA_FRAME) -> str:
        if self.latest_rgb is not None and self.latest_rgb.header.frame_id:
            return self.latest_rgb.header.frame_id
        if self.latest_camera_info is not None and self.latest_camera_info.header.frame_id:
            return self.latest_camera_info.header.frame_id
        return fallback

    def lookup_camera_pose(
        self,
        world_frame: str,
        camera_frame: str | None,
        timeout_sec: float,
    ) -> FrameTransform:
        source_frame = camera_frame or self.get_camera_frame()
        return self.lookup_transform(
            target_frame=world_frame,
            source_frame=source_frame,
            timeout_sec=timeout_sec,
        )

    def lookup_transform(
        self,
        target_frame: str,
        source_frame: str,
        timeout_sec: float,
    ) -> FrameTransform:
        msg = self.tf_buffer.lookup_transform(
            target_frame,
            source_frame,
            Time(),
            timeout=Duration(seconds=float(timeout_sec)),
        )
        return FrameTransform.from_msg(msg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb-topic", default=DEFAULT_RGB_TOPIC)
    parser.add_argument("--camera-info-topic", default=DEFAULT_CAMERA_INFO_TOPIC)
    parser.add_argument("--world-frame", default=DEFAULT_WORLD_FRAME)
    parser.add_argument("--camera-frame", default=None)
    parser.add_argument("--end-effector-frame", default=DEFAULT_END_EFFECTOR_FRAME)
    parser.add_argument("--robot-base-frame", default=DEFAULT_AMR_FRAME)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--lookup-timeout", type=float, default=0.3)
    parser.add_argument("--warmup-sec", type=float, default=1.0)

    parser.add_argument("--image", default=None, help="Optional local RGB/RGBA image")
    parser.add_argument(
        "--reuse-result-json",
        default=None,
        help="Reuse a previous main_vlm_* result JSON and skip image YOLOE inference.",
    )
    parser.add_argument("--model", default=DEFAULT_YOLOE_SEG_MODEL)
    parser.add_argument("--classes", nargs="+", default=["teddy bear"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--conf", type=float, default=0.01)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=10)

    parser.add_argument("--target-world-z", type=float, default=DEFAULT_TARGET_Z_M)
    parser.add_argument("--target-world-z-mm", type=float, default=None)
    parser.add_argument(
        "--reference-world",
        "--asset-world",
        dest="reference_world",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="Reference object xyz used for error reporting.",
    )
    parser.add_argument(
        "--reference-world-xy",
        "--asset-world-xy",
        dest="reference_world_xy",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        help="Reference object xy. z defaults to --target-world-z/--target-world-z-mm.",
    )
    parser.add_argument(
        "--reference-frame",
        "--asset-frame",
        dest="reference_frame",
        default=None,
        help="Frame for --reference-world/--asset-world. Defaults to --world-frame.",
    )
    parser.add_argument("--center-tolerance-px", type=float, default=20.0)
    parser.add_argument("--min-grasp-line-px", type=float, default=8.0)
    parser.add_argument("--mask-erode", type=int, default=1)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--camera-info-fallback",
        choices=("d455i-rgb", "none"),
        default="d455i-rgb",
        help="Use D455i RGB spec-based intrinsics when /camera_info is unavailable.",
    )
    parser.add_argument("--fallback-camera-width", type=int, default=DEFAULT_D455I_RGB_WIDTH)
    parser.add_argument("--fallback-camera-height", type=int, default=DEFAULT_D455I_RGB_HEIGHT)
    parser.add_argument("--fallback-rgb-hfov-deg", type=float, default=DEFAULT_D455I_RGB_HFOV_DEG)
    parser.add_argument("--fallback-rgb-vfov-deg", type=float, default=DEFAULT_D455I_RGB_VFOV_DEG)
    parser.add_argument(
        "--camera-ray-convention",
        choices=("isaac-y-forward", "isaac-usd", "ros-optical"),
        default="isaac-y-forward",
        help=(
            "Use isaac-y-forward for the current /rgb Camera TF, where local "
            "+Y is depth/forward and local +Z is image-down."
        ),
    )

    parser.add_argument("--send-pick", action="store_true")
    parser.add_argument("--drop-world", "--end", dest="drop_world", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--pick-command-frame",
        choices=sorted(M0609_COMMAND_FRAMES),
        default=None,
        help=(
            "Frame label sent to the M0609 pick/load controller. Defaults to "
            "--world-frame when supported, otherwise world."
        ),
    )
    parser.add_argument(
        "--pick-start-source",
        choices=("grasp-center", "object-center"),
        default="grasp-center",
        help="World point used as the M0609 pick start before optional offset.",
    )
    parser.add_argument("--pick-offset", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--pick-offset-mm", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--pick-offset-report",
        default=None,
        help="coord_check JSON report whose best_match offset is added in world frame.",
    )
    parser.add_argument(
        "--pick-offset-report-target",
        choices=("bbox-center", "prim-xyz"),
        default="bbox-center",
        help="Which coord_check recommended offset to use from --pick-offset-report.",
    )
    parser.add_argument(
        "--pick-offset-frame",
        choices=("world", "camera", "end_effector", "robot_base"),
        default="world",
    )
    parser.add_argument(
        "--pick-offset-rotation-mode",
        choices=("yaw-only", "full-3d"),
        default="yaw-only",
    )
    parser.add_argument(
        "--gripper-close-joint",
        type=float,
        default=None,
        help="Direct close joint target for coord_only pick. 0.0=open, about 0.5=strongly closed.",
    )
    parser.add_argument("--allow-uncentered-pick", action="store_true")
    parser.add_argument("--pick-discovery-timeout", type=float, default=3.0)
    parser.add_argument("--pick-result-timeout", type=float, default=120.0)
    return parser.parse_args(remove_ros_args()[1:])


def target_world_z_from_args(args: argparse.Namespace) -> float:
    if args.target_world_z_mm is not None:
        return float(args.target_world_z_mm) / 1000.0
    return float(args.target_world_z)


def reference_xyz_from_args(args: argparse.Namespace) -> np.ndarray | None:
    if args.reference_world is not None:
        return np.asarray(args.reference_world, dtype=np.float64).reshape(3)
    if args.reference_world_xy is not None:
        return np.array(
            [
                float(args.reference_world_xy[0]),
                float(args.reference_world_xy[1]),
                target_world_z_from_args(args),
            ],
            dtype=np.float64,
        )
    return None


def reference_frame_from_args(args: argparse.Namespace) -> str:
    return str(args.reference_frame or args.world_frame).strip()


def align_reference_to_planning_frame(
    camera_client: OneShotCameraClient,
    reference_xyz: np.ndarray | None,
    args: argparse.Namespace,
) -> tuple[np.ndarray | None, str | None, str | None]:
    if reference_xyz is None:
        return None, None, None

    source_frame = reference_frame_from_args(args)
    target_frame = str(args.world_frame).strip()
    if source_frame == target_frame:
        return np.asarray(reference_xyz, dtype=np.float64).reshape(3), source_frame, target_frame

    try:
        transform = camera_client.lookup_transform(
            target_frame=target_frame,
            source_frame=source_frame,
            timeout_sec=args.lookup_timeout,
        )
    except TransformException as exc:
        raise RuntimeError(
            "Could not align reference coordinate frame: "
            f"{target_frame} <- {source_frame}. "
            "Use a reference frame that matches --world-frame, or publish the TF between them."
        ) from exc
    return transform.transform_point(reference_xyz), source_frame, target_frame


def output_dir_from_args(args: argparse.Namespace) -> Path:
    path = Path(args.output_dir).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_filename_part(text: object, fallback: str = "value") -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("._-")
    return value or fallback


def run_stem(args: argparse.Namespace) -> str:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    model_name = safe_filename_part(Path(args.model).stem, "model")
    class_name = safe_filename_part("_".join(args.classes), "prompt")
    return f"picking_{stamp}_{model_name}_{class_name}"


def load_rgb_image(image_path: str | Path) -> np.ndarray:
    path = Path(image_path).expanduser()
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Failed to read image: {path}")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def focal_length_from_fov(size_px: int, fov_deg: float) -> float:
    return (float(size_px) * 0.5) / math.tan(math.radians(float(fov_deg)) * 0.5)


def make_camera_info_from_fov(
    *,
    width: int,
    height: int,
    hfov_deg: float,
    vfov_deg: float,
    frame_id: str,
    stamp,
) -> CameraInfo:
    if width <= 0 or height <= 0:
        raise ValueError("fallback CameraInfo width and height must be positive")
    fx = focal_length_from_fov(width, hfov_deg)
    fy = focal_length_from_fov(height, vfov_deg)
    cx = (float(width) - 1.0) * 0.5
    cy = (float(height) - 1.0) * 0.5

    msg = CameraInfo()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.width = int(width)
    msg.height = int(height)
    msg.distortion_model = "plumb_bob"
    msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
    msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return msg


def maybe_apply_camera_info_fallback(
    node: Node,
    camera_client: OneShotCameraClient,
    args: argparse.Namespace,
) -> None:
    existing = camera_client.latest_camera_info
    existing_is_fallback = camera_client.camera_info_source.startswith("fallback:")
    if existing is not None and not existing_is_fallback:
        return
    if args.camera_info_fallback == "none":
        return

    width = int(args.fallback_camera_width)
    height = int(args.fallback_camera_height)
    frame_id = args.camera_frame or DEFAULT_CAMERA_FRAME
    if camera_client.latest_rgb is not None:
        width = int(camera_client.latest_rgb.width) or width
        height = int(camera_client.latest_rgb.height) or height
        if camera_client.latest_rgb.header.frame_id:
            frame_id = camera_client.latest_rgb.header.frame_id

    if (
        existing is not None
        and int(existing.width) == width
        and int(existing.height) == height
        and existing.header.frame_id == frame_id
    ):
        return

    camera_info = make_camera_info_from_fov(
        width=width,
        height=height,
        hfov_deg=float(args.fallback_rgb_hfov_deg),
        vfov_deg=float(args.fallback_rgb_vfov_deg),
        frame_id=frame_id,
        stamp=node.get_clock().now().to_msg(),
    )
    camera_client.set_fallback_camera_info(camera_info, source=f"fallback:{args.camera_info_fallback}")
    if not camera_client._fallback_camera_info_logged:
        node.get_logger().warning(
            f"No CameraInfo received on {args.camera_info_topic}; using "
            f"{args.camera_info_fallback} fallback intrinsics "
            f"{width}x{height}, FOV {args.fallback_rgb_hfov_deg}x"
            f"{args.fallback_rgb_vfov_deg} deg, frame '{frame_id}'."
        )
        camera_client._fallback_camera_info_logged = True


def wait_for_inputs(
    node: Node,
    camera_client: OneShotCameraClient,
    args: argparse.Namespace,
    needs_live_rgb: bool,
) -> bool:
    deadline = time.monotonic() + max(0.1, float(args.timeout))
    warmup_deadline = min(deadline, time.monotonic() + max(0.0, float(args.warmup_sec)))
    maybe_apply_camera_info_fallback(node, camera_client, args)
    while rclpy.ok() and time.monotonic() < warmup_deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        maybe_apply_camera_info_fallback(node, camera_client, args)

    last_tf_error = ""
    while rclpy.ok() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        maybe_apply_camera_info_fallback(node, camera_client, args)
        if camera_client.latest_camera_info is None:
            continue
        if needs_live_rgb and camera_client.latest_rgb is None:
            continue
        try:
            camera_client.lookup_camera_pose(
                world_frame=args.world_frame,
                camera_frame=args.camera_frame,
                timeout_sec=args.lookup_timeout,
            )
        except TransformException as exc:
            last_tf_error = str(exc)
            continue
        return True
    if (
        camera_client.latest_camera_info is not None
        and (not needs_live_rgb or camera_client.latest_rgb is not None)
        and not last_tf_error
    ):
        try:
            camera_client.lookup_camera_pose(
                world_frame=args.world_frame,
                camera_frame=args.camera_frame,
                timeout_sec=args.lookup_timeout,
            )
        except TransformException as exc:
            last_tf_error = str(exc)
    missing = []
    if camera_client.latest_camera_info is None:
        missing.append(f"CameraInfo({args.camera_info_topic})")
    if needs_live_rgb and camera_client.latest_rgb is None:
        missing.append(f"RGB({args.rgb_topic})")
    if last_tf_error:
        source_frame = args.camera_frame or camera_client.get_camera_frame()
        missing.append(f"TF({args.world_frame}<-{source_frame}: {last_tf_error})")
    if missing:
        node.get_logger().error("Missing inputs at timeout: " + "; ".join(missing))
    return False


def image_from_inputs(
    camera_client: OneShotCameraClient,
    args: argparse.Namespace,
) -> np.ndarray | None:
    if args.image is not None:
        return load_rgb_image(args.image)
    if args.reuse_result_json is not None:
        return image_from_result_json(args.reuse_result_json)
    if camera_client.latest_rgb is None:
        return None
    return camera_client.bridge.imgmsg_to_cv2(camera_client.latest_rgb, desired_encoding="rgb8")


def image_from_result_json(result_json: str | Path) -> np.ndarray | None:
    path = Path(result_json).expanduser()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    image_path = data.get("image")
    if image_path:
        try:
            return load_rgb_image(image_path)
        except Exception:
            pass

    overlay_path = data.get("overlay_path")
    if overlay_path:
        try:
            return load_rgb_image(overlay_path)
        except Exception:
            pass
    return None


def run_yoloe_if_needed(
    image_rgb: np.ndarray | None,
    args: argparse.Namespace,
) -> tuple[list[SegmentationDetection], bool]:
    if args.reuse_result_json is not None:
        return load_detections_from_result_json(args.reuse_result_json), False
    if image_rgb is None:
        raise RuntimeError("An image is required when not reusing a previous YOLOE result")

    segmenter = YoloeSegmentationClient(
        model_path=args.model,
        classes=args.classes,
        device=args.device,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
    )
    return segmenter.detect(image_rgb), True


def load_detections_from_result_json(result_json: str | Path) -> list[SegmentationDetection]:
    path = Path(result_json).expanduser()
    data = json.loads(path.read_text(encoding="utf-8"))
    detection_items = data.get("detections") or []
    mask_paths = data.get("mask_paths") or []
    if not mask_paths and data.get("mask_path"):
        mask_paths = [data["mask_path"]]
    detections: list[SegmentationDetection] = []
    for idx, item in enumerate(detection_items):
        mask = None
        if idx < len(mask_paths):
            mask_img = cv2.imread(str(Path(mask_paths[idx]).expanduser()), cv2.IMREAD_GRAYSCALE)
            if mask_img is not None:
                mask = (mask_img > 0).astype(np.uint8)
        polygon = item.get("polygon_xy")
        detections.append(
            SegmentationDetection(
                label=str(item.get("label", "object")),
                confidence=float(item.get("confidence", 0.0)),
                class_id=int(item.get("class_id", -1)),
                bbox_xyxy=tuple(float(v) for v in item.get("bbox_xyxy", [0, 0, 0, 0])),
                mask_center_uv=tuple(float(v) for v in item.get("mask_center_uv", [0, 0])),
                mask_area_px=int(item.get("mask_area_px", int(np.count_nonzero(mask)) if mask is not None else 0)),
                polygon_xy=np.asarray(polygon, dtype=np.float32) if polygon is not None else None,
                mask=mask,
            )
        )
    detections.sort(key=lambda det: det.confidence, reverse=True)
    return detections


def fallback_mask_from_bbox(
    bbox_xyxy: Sequence[float],
    image_shape: Sequence[int],
) -> np.ndarray:
    height, width = int(image_shape[0]), int(image_shape[1])
    x1, y1, x2, y2 = [int(round(value)) for value in bbox_xyxy]
    x1, x2 = sorted((max(0, x1), min(width - 1, x2)))
    y1, y2 = sorted((max(0, y1), min(height - 1, y2)))
    mask = np.zeros((height, width), dtype=np.uint8)
    if x2 >= x1 and y2 >= y1:
        mask[y1 : y2 + 1, x1 : x2 + 1] = 1
    return mask


def find_horizontal_grasp_line(
    detection: SegmentationDetection,
    image_shape: Sequence[int],
    min_length_px: float,
    erode_iterations: int,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], float]:
    if detection.mask is None:
        mask = fallback_mask_from_bbox(detection.bbox_xyxy, image_shape)
    else:
        mask = (np.asarray(detection.mask) > 0).astype(np.uint8)

    working = mask
    if erode_iterations > 0 and np.count_nonzero(working) > 0:
        kernel = np.ones((3, 3), dtype=np.uint8)
        eroded = cv2.erode(working, kernel, iterations=int(erode_iterations))
        if np.count_nonzero(eroded) > 0:
            working = eroded

    object_u, object_v = detection.mask_center_uv
    best: tuple[float, int, int, int] | None = None
    for v, row in enumerate(working.astype(bool)):
        padded = np.pad(row, (1, 1), constant_values=False)
        starts = np.where((~padded[:-1]) & padded[1:])[0]
        ends = np.where(padded[:-1] & (~padded[1:]))[0] - 1
        for start, end in zip(starts, ends):
            length = int(end - start + 1)
            if length < min_length_px:
                continue
            center_u = 0.5 * (start + end)
            center_penalty = 0.02 * abs(float(v) - float(object_v)) + 0.005 * abs(center_u - float(object_u))
            score = float(length) - center_penalty
            if best is None or score > best[0]:
                best = (score, int(start), int(end), int(v))

    if best is None:
        raise RuntimeError("Could not find a horizontal grasp line inside the segmentation mask")

    _, start_x, end_x, v = best
    start_uv = (float(start_x), float(v))
    end_uv = (float(end_x), float(v))
    center_uv = (0.5 * (start_x + end_x), float(v))
    return start_uv, end_uv, center_uv, float(end_x - start_x + 1)


def build_picking_plan(
    detection: SegmentationDetection,
    image_rgb: np.ndarray | None,
    camera_info: CameraInfo,
    camera_pose_world: FrameTransform,
    args: argparse.Namespace,
    reference_input_xyz: np.ndarray | None = None,
    reference_input_frame: str | None = None,
    reference_aligned_xyz: np.ndarray | None = None,
    reference_aligned_frame: str | None = None,
) -> PickingPlan:
    if image_rgb is not None:
        image_height, image_width = image_rgb.shape[:2]
    elif detection.mask is not None:
        image_height, image_width = detection.mask.shape[:2]
    else:
        image_width = int(camera_info.width)
        image_height = int(camera_info.height)
    if image_width <= 0 or image_height <= 0:
        raise RuntimeError("Cannot determine image size for picking plan")

    target_z = target_world_z_from_args(args)
    image_center_uv = ((image_width - 1.0) * 0.5, (image_height - 1.0) * 0.5)
    object_center_uv = detection.mask_center_uv
    pixel_error = (
        float(object_center_uv[0] - image_center_uv[0]),
        float(object_center_uv[1] - image_center_uv[1]),
    )
    normalized_error = (
        pixel_error[0] / float(image_width),
        pixel_error[1] / float(image_height),
    )
    centered = math.hypot(pixel_error[0], pixel_error[1]) <= float(args.center_tolerance_px)

    object_world = pixel_to_world_on_z_plane(
        uv=object_center_uv,
        camera_info=camera_info,
        camera_pose_world=camera_pose_world,
        world_z_m=target_z,
        image_width=image_width,
        image_height=image_height,
        camera_ray_convention=args.camera_ray_convention,
    )
    camera_center_world = pixel_to_world_on_z_plane(
        uv=image_center_uv,
        camera_info=camera_info,
        camera_pose_world=camera_pose_world,
        world_z_m=target_z,
        image_width=image_width,
        image_height=image_height,
        camera_ray_convention=args.camera_ray_convention,
    )
    suggested_shift_xy = object_world[:2] - camera_center_world[:2]

    start_uv, end_uv, line_center_uv, length_px = find_horizontal_grasp_line(
        detection=detection,
        image_shape=(image_height, image_width),
        min_length_px=float(args.min_grasp_line_px),
        erode_iterations=max(0, int(args.mask_erode)),
    )
    start_world = pixel_to_world_on_z_plane(
        uv=start_uv,
        camera_info=camera_info,
        camera_pose_world=camera_pose_world,
        world_z_m=target_z,
        image_width=image_width,
        image_height=image_height,
        camera_ray_convention=args.camera_ray_convention,
    )
    end_world = pixel_to_world_on_z_plane(
        uv=end_uv,
        camera_info=camera_info,
        camera_pose_world=camera_pose_world,
        world_z_m=target_z,
        image_width=image_width,
        image_height=image_height,
        camera_ray_convention=args.camera_ray_convention,
    )
    grasp_center_world = pixel_to_world_on_z_plane(
        uv=line_center_uv,
        camera_info=camera_info,
        camera_pose_world=camera_pose_world,
        world_z_m=target_z,
        image_width=image_width,
        image_height=image_height,
        camera_ray_convention=args.camera_ray_convention,
    )
    line_delta = end_world[:2] - start_world[:2]
    yaw_world_deg = math.degrees(math.atan2(float(line_delta[1]), float(line_delta[0])))

    reference = None
    if reference_aligned_xyz is not None:
        ref_aligned = np.asarray(reference_aligned_xyz, dtype=np.float64).reshape(3)
        object_error = object_world - ref_aligned
        grasp_error = grasp_center_world - ref_aligned
        reference = CoordinateReference(
            input_xyz=np.asarray(
                reference_input_xyz if reference_input_xyz is not None else ref_aligned,
                dtype=np.float64,
            ).reshape(3),
            input_frame=str(reference_input_frame or reference_aligned_frame or args.world_frame),
            aligned_xyz=ref_aligned,
            aligned_frame=str(reference_aligned_frame or args.world_frame),
            object_error_xyz_m=object_error,
            object_error_total_m=float(np.linalg.norm(object_error)),
            grasp_error_xyz_m=grasp_error,
            grasp_error_total_m=float(np.linalg.norm(grasp_error)),
        )

    return PickingPlan(
        detection=detection,
        image_size_wh=(int(image_width), int(image_height)),
        image_center_uv=image_center_uv,
        object_center_uv=object_center_uv,
        pixel_error_uv=pixel_error,
        normalized_error_uv=normalized_error,
        centered=centered,
        object_world_xyz=object_world,
        camera_center_world_xyz=camera_center_world,
        suggested_camera_shift_world_xy_m=suggested_shift_xy,
        grasp_line=HorizontalGraspLine(
            start_uv=start_uv,
            end_uv=end_uv,
            center_uv=line_center_uv,
            length_px=length_px,
            start_world_xyz=start_world,
            end_world_xyz=end_world,
            center_world_xyz=grasp_center_world,
            yaw_world_deg=yaw_world_deg,
        ),
        reference=reference,
    )


def draw_picking_overlay(
    image_rgb: np.ndarray | None,
    detection: SegmentationDetection,
    plan: PickingPlan,
    output_path: Path,
) -> Path:
    width, height = plan.image_size_wh
    if image_rgb is None:
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
    else:
        canvas = np.asarray(image_rgb).copy()[:, :, :3]

    overlay = canvas.copy()
    if detection.mask is not None:
        mask = np.asarray(detection.mask) > 0
        overlay[mask] = np.array((255, 80, 80), dtype=np.uint8)
    canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0.0)

    x1, y1, x2, y2 = [int(round(value)) for value in detection.bbox_xyxy]
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 80, 80), 2)

    image_center = tuple(int(round(value)) for value in plan.image_center_uv)
    object_center = tuple(int(round(value)) for value in plan.object_center_uv)
    line_start = tuple(int(round(value)) for value in plan.grasp_line.start_uv)
    line_end = tuple(int(round(value)) for value in plan.grasp_line.end_uv)
    line_center = tuple(int(round(value)) for value in plan.grasp_line.center_uv)

    cv2.drawMarker(canvas, image_center, (80, 160, 255), cv2.MARKER_CROSS, 22, 2)
    cv2.drawMarker(canvas, object_center, (255, 80, 80), cv2.MARKER_TILTED_CROSS, 22, 2)
    cv2.arrowedLine(canvas, image_center, object_center, (80, 160, 255), 2, tipLength=0.08)
    cv2.line(canvas, line_start, line_end, (80, 240, 120), 3)
    cv2.circle(canvas, line_center, 5, (80, 240, 120), -1)

    label = f"{detection.label} {detection.confidence:.2f}"
    cv2.putText(canvas, label, (max(0, x1), max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 80, 80), 1)
    cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return output_path


def save_mask(detection: SegmentationDetection, output_path: Path) -> Path | None:
    if detection.mask is None:
        return None
    cv2.imwrite(str(output_path), (np.asarray(detection.mask) > 0).astype(np.uint8) * 255)
    return output_path


def array_to_list(values: Sequence[float] | np.ndarray) -> list[float]:
    return [float(value) for value in np.asarray(values, dtype=np.float64).reshape(-1)]


def detection_to_dict(detection: SegmentationDetection) -> dict[str, object]:
    data: dict[str, object] = {
        "label": detection.label,
        "confidence": detection.confidence,
        "class_id": detection.class_id,
        "bbox_xyxy": list(detection.bbox_xyxy),
        "mask_center_uv": list(detection.mask_center_uv),
        "mask_area_px": detection.mask_area_px,
    }
    if detection.polygon_xy is not None:
        data["polygon_xy"] = np.asarray(detection.polygon_xy, dtype=float).tolist()
    return data


def plan_to_dict(plan: PickingPlan) -> dict[str, object]:
    data: dict[str, object] = {
        "image_size_wh": list(plan.image_size_wh),
        "image_center_uv": list(plan.image_center_uv),
        "object_center_uv": list(plan.object_center_uv),
        "pixel_error_uv": list(plan.pixel_error_uv),
        "normalized_error_uv": list(plan.normalized_error_uv),
        "centered": plan.centered,
        "object_world_xyz_m": array_to_list(plan.object_world_xyz),
        "camera_center_world_xyz_m": array_to_list(plan.camera_center_world_xyz),
        "suggested_camera_shift_world_xy_m": array_to_list(plan.suggested_camera_shift_world_xy_m),
        "grasp_line": {
            "start_uv": list(plan.grasp_line.start_uv),
            "end_uv": list(plan.grasp_line.end_uv),
            "center_uv": list(plan.grasp_line.center_uv),
            "length_px": plan.grasp_line.length_px,
            "start_world_xyz_m": array_to_list(plan.grasp_line.start_world_xyz),
            "end_world_xyz_m": array_to_list(plan.grasp_line.end_world_xyz),
            "center_world_xyz_m": array_to_list(plan.grasp_line.center_world_xyz),
            "yaw_world_deg": plan.grasp_line.yaw_world_deg,
        },
    }
    if plan.reference is not None:
        data["reference"] = {
            "input_xyz_m": array_to_list(plan.reference.input_xyz),
            "input_frame": plan.reference.input_frame,
            "aligned_xyz_m": array_to_list(plan.reference.aligned_xyz),
            "aligned_frame": plan.reference.aligned_frame,
            "object_error_xyz_m": array_to_list(plan.reference.object_error_xyz_m),
            "object_error_abs_xyz_m": array_to_list(np.abs(plan.reference.object_error_xyz_m)),
            "object_error_total_m": plan.reference.object_error_total_m,
            "grasp_error_xyz_m": array_to_list(plan.reference.grasp_error_xyz_m),
            "grasp_error_abs_xyz_m": array_to_list(np.abs(plan.reference.grasp_error_xyz_m)),
            "grasp_error_total_m": plan.reference.grasp_error_total_m,
        }
    return data


def save_result_json(
    output_path: Path,
    args: argparse.Namespace,
    detections: Sequence[SegmentationDetection],
    plan: PickingPlan | None,
    overlay_path: Path | None,
    mask_path: Path | None,
    yoloe_ran: bool,
    camera_pose: FrameTransform,
) -> None:
    payload = {
        "model": args.model,
        "classes": list(args.classes),
        "normalized_classes": [normalize_yoloe_class_prompt(item) for item in args.classes],
        "image": args.image,
        "reuse_result_json": args.reuse_result_json,
        "yoloe_ran": yoloe_ran,
        "world_frame": args.world_frame,
        "camera_frame": args.camera_frame,
        "camera_ray_convention": args.camera_ray_convention,
        "target_world_z_m": target_world_z_from_args(args),
        "reference_world": args.reference_world,
        "reference_world_xy": args.reference_world_xy,
        "reference_frame": reference_frame_from_args(args),
        "pick_offset_report": args.pick_offset_report,
        "pick_offset_report_target": args.pick_offset_report_target,
        "center_tolerance_px": args.center_tolerance_px,
        "detections": [detection_to_dict(item) for item in detections],
        "selected_plan": plan_to_dict(plan) if plan is not None else None,
        "camera_pose_world": {
            "source_frame": camera_pose.source_frame,
            "target_frame": camera_pose.target_frame,
            "xyz_m": list(camera_pose.translation_m),
            "rpy_deg": list(camera_pose.rpy_deg),
        },
        "overlay_path": str(overlay_path) if overlay_path is not None else None,
        "mask_path": str(mask_path) if mask_path is not None else None,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def print_plan(plan: PickingPlan) -> None:
    print("========== VLM picking plan ==========")
    print(f"label/conf                 : {plan.detection.label} / {plan.detection.confidence:.4f}")
    print(f"image size wh [px]         : {plan.image_size_wh}")
    print(f"image center uv [px]       : {format_vec(plan.image_center_uv)}")
    print(f"object center uv [px]      : {format_vec(plan.object_center_uv)}")
    print(f"pixel error uv [px]        : {format_vec(plan.pixel_error_uv)}")
    print(f"normalized error uv        : {format_vec(plan.normalized_error_uv)}")
    print(f"centered                   : {plan.centered}")
    print(f"object world xyz [m]       : {format_vec(plan.object_world_xyz)}")
    print(f"camera-center hit xyz [m]  : {format_vec(plan.camera_center_world_xyz)}")
    print(f"suggest camera shift xy [m]: {format_vec(plan.suggested_camera_shift_world_xy_m)}")
    print(f"grasp line uv start/end    : {format_vec(plan.grasp_line.start_uv)} -> {format_vec(plan.grasp_line.end_uv)}")
    print(f"grasp line length [px]     : {plan.grasp_line.length_px:.2f}")
    print(f"grasp center world [m]     : {format_vec(plan.grasp_line.center_world_xyz)}")
    print(f"grasp yaw world [deg]      : {plan.grasp_line.yaw_world_deg:.3f}")
    if plan.reference is not None:
        print(f"reference input xyz [m]    : {format_vec(plan.reference.input_xyz)} ({plan.reference.input_frame})")
        print(f"reference aligned xyz [m]  : {format_vec(plan.reference.aligned_xyz)} ({plan.reference.aligned_frame})")
        print(f"object err xyz signed [m]  : {format_vec(plan.reference.object_error_xyz_m)}")
        print(f"object err xyz abs [m]     : {format_vec(np.abs(plan.reference.object_error_xyz_m))}")
        print(f"object total err [m]       : {plan.reference.object_error_total_m:.6f}")
        print(f"grasp err xyz signed [m]   : {format_vec(plan.reference.grasp_error_xyz_m)}")
        print(f"grasp err xyz abs [m]      : {format_vec(np.abs(plan.reference.grasp_error_xyz_m))}")
        print(f"grasp total err [m]        : {plan.reference.grasp_error_total_m:.6f}")
    print("======================================")


def pick_offset_from_args(args: argparse.Namespace) -> np.ndarray:
    if args.pick_offset_mm is not None:
        return np.asarray(args.pick_offset_mm, dtype=np.float64).reshape(3) / 1000.0
    if args.pick_offset is not None:
        return np.asarray(args.pick_offset, dtype=np.float64).reshape(3)
    return np.zeros(3, dtype=np.float64)


def resolve_report_path(path_text: str | Path) -> Path:
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path
    cwd_path = Path.cwd() / path
    if cwd_path.is_file():
        return cwd_path
    vlm_test_path = DEFAULT_OUTPUT_DIR / path
    if vlm_test_path.is_file():
        return vlm_test_path
    return cwd_path


def pick_offset_from_coord_check_report(args: argparse.Namespace) -> np.ndarray:
    if not args.pick_offset_report:
        return np.zeros(3, dtype=np.float64)

    report_path = resolve_report_path(args.pick_offset_report)
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Failed to read --pick-offset-report {report_path}: {exc}") from exc

    status = payload.get("status")
    if status and status != "ok":
        raise RuntimeError(
            f"--pick-offset-report is not a valid coord_check comparison "
            f"(status={status!r}): {report_path}"
        )

    best = payload.get("best_match")
    if not best:
        raise RuntimeError(f"--pick-offset-report has no best_match: {report_path}")

    if args.pick_offset_report_target == "prim-xyz":
        key = "recommended_world_offset_to_prim_xyz_m"
    else:
        key = "recommended_world_offset_to_bbox_center_xyz_m"
    values = best.get(key)
    if values is None:
        raise RuntimeError(f"--pick-offset-report missing {key}: {report_path}")
    return np.asarray(values, dtype=np.float64).reshape(3)


def yaw_only_rotation_matrix(transform: FrameTransform) -> np.ndarray:
    yaw = float(transform.rpy_rad[2])
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    return np.array(
        [
            [cos_yaw, -sin_yaw, 0.0],
            [sin_yaw, cos_yaw, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def offset_rotation_from_transform(transform: FrameTransform, mode: str) -> np.ndarray:
    if mode == "full-3d":
        return transform.rotation_matrix
    return yaw_only_rotation_matrix(transform)


def resolve_pick_offset_world(
    camera_client: OneShotCameraClient,
    camera_pose: FrameTransform,
    args: argparse.Namespace,
) -> np.ndarray:
    offset = pick_offset_from_args(args)
    report_offset_world = pick_offset_from_coord_check_report(args)

    frame = str(args.pick_offset_frame).strip()
    if frame == "world":
        manual_offset_world = offset
    elif frame == "camera":
        transform = camera_pose
        manual_offset_world = (
            offset_rotation_from_transform(transform, args.pick_offset_rotation_mode) @ offset
            if np.any(offset)
            else offset
        )
    elif frame == "end_effector":
        transform = camera_client.lookup_transform(
            target_frame=args.world_frame,
            source_frame=args.end_effector_frame,
            timeout_sec=args.lookup_timeout,
        )
        manual_offset_world = (
            offset_rotation_from_transform(transform, args.pick_offset_rotation_mode) @ offset
            if np.any(offset)
            else offset
        )
    elif frame == "robot_base":
        transform = camera_client.lookup_transform(
            target_frame=args.world_frame,
            source_frame=args.robot_base_frame,
            timeout_sec=args.lookup_timeout,
        )
        manual_offset_world = (
            offset_rotation_from_transform(transform, args.pick_offset_rotation_mode) @ offset
            if np.any(offset)
            else offset
        )
    else:
        raise RuntimeError(f"Unsupported pick offset frame: {frame}")

    return manual_offset_world + report_offset_world


def pick_command_frame_from_args(args: argparse.Namespace) -> str:
    if args.pick_command_frame:
        return str(args.pick_command_frame).strip().lower()
    world_frame = str(args.world_frame).strip().lower()
    if world_frame in M0609_COMMAND_FRAMES:
        return world_frame
    return "world"


def pick_start_from_plan(
    plan: PickingPlan,
    camera_client: OneShotCameraClient,
    camera_pose: FrameTransform,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    if args.pick_start_source == "object-center":
        base_start = np.asarray(plan.object_world_xyz, dtype=np.float64).reshape(3)
    else:
        base_start = np.asarray(plan.grasp_line.center_world_xyz, dtype=np.float64).reshape(3)
    offset_world = resolve_pick_offset_world(camera_client, camera_pose, args)
    return base_start + offset_world, offset_world


def pick_command_metadata(
    plan: PickingPlan,
    pick_start_world: np.ndarray,
    offset_world: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, object]:
    return {
        "label": plan.detection.label,
        "confidence": float(plan.detection.confidence),
        "object_world_xyz_m": array_to_list(plan.object_world_xyz),
        "grasp_center_world_xyz_m": array_to_list(plan.grasp_line.center_world_xyz),
        "pick_start_world_xyz_m": array_to_list(pick_start_world),
        "pick_offset_world_xyz_m": array_to_list(offset_world),
        "pick_start_source": args.pick_start_source,
        "pick_offset_frame": args.pick_offset_frame,
        "pick_offset_rotation_mode": args.pick_offset_rotation_mode,
        "pick_offset_report": args.pick_offset_report,
        "pick_offset_report_target": args.pick_offset_report_target,
        "grasp_yaw_world_deg": float(plan.grasp_line.yaw_world_deg),
        "pixel_error_uv": list(plan.pixel_error_uv),
        "centered": bool(plan.centered),
    }


def maybe_send_pick(
    node: Node,
    camera_client: OneShotCameraClient,
    camera_pose: FrameTransform,
    args: argparse.Namespace,
    plan: PickingPlan,
) -> bool:
    if not args.send_pick:
        return True
    if not plan.centered and not args.allow_uncentered_pick:
        node.get_logger().warning(
            "Pick command skipped because object is not centered. "
            "Use --allow-uncentered-pick to override."
        )
        return False
    if args.drop_world is None:
        node.get_logger().error("--send-pick requires --drop-world X Y Z")
        return False

    from M0609.robot_arm import PickLoadClient, PickLoadRequest

    done: dict[str, bool] = {"finished": False, "success": False}

    def on_done(result) -> None:
        done["finished"] = True
        done["success"] = bool(result.success)

    client = PickLoadClient(node)
    try:
        pick_start, offset_world = pick_start_from_plan(plan, camera_client, camera_pose, args)
    except Exception as exc:
        node.get_logger().error(f"failed to resolve pick start/offset: {exc}")
        return False

    command_frame = pick_command_frame_from_args(args)
    if command_frame != str(args.world_frame).strip().lower():
        node.get_logger().warning(
            f"Planning frame is {args.world_frame!r}, sending M0609 command as {command_frame!r}."
        )
    request = PickLoadRequest(
        start=array_to_list(pick_start),
        end=[float(value) for value in args.drop_world],
        frame=command_frame,
        gripper_width_m=None if args.gripper_close_joint is not None else 0.05,
        gripper_close_joint=args.gripper_close_joint,
        metadata=pick_command_metadata(plan, pick_start, offset_world, args),
    )
    command_id = client.send(
        request,
        on_done=on_done,
        result_timeout_sec=args.pick_result_timeout,
        discovery_timeout_sec=args.pick_discovery_timeout,
    )
    node.get_logger().info(
        "M0609 pick command issued "
        f"id={command_id}, frame={command_frame}, "
        f"start={format_vec(request.start)}, end={format_vec(request.end)}"
    )

    deadline = time.monotonic() + max(0.1, float(args.pick_result_timeout))
    while rclpy.ok() and not done["finished"] and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    return bool(done["success"])


def main() -> int:
    args = parse_args()
    output_dir = output_dir_from_args(args)
    stem = run_stem(args)
    overlay_path = output_dir / f"{stem}_overlay.png"
    result_json_path = output_dir / f"{stem}_result.json"
    mask_path = output_dir / f"{stem}_mask.png"

    needs_live_rgb = args.image is None and args.reuse_result_json is None
    subscribe_rgb = needs_live_rgb

    if not rclpy.ok():
        rclpy.init()
    node = Node("main_vlm_picking_test")
    camera_client = OneShotCameraClient(
        node=node,
        camera_info_topic=args.camera_info_topic,
        rgb_topic=args.rgb_topic,
        subscribe_rgb=subscribe_rgb,
    )

    try:
        if args.reuse_result_json:
            node.get_logger().info("Reusing previous segmentation JSON; YOLOE will be skipped.")
        elif args.image:
            node.get_logger().info("Using local image file; ROS RGB image subscription is not created.")
        else:
            node.get_logger().info("Capturing exactly one ROS RGB frame for YOLOE.")

        if not wait_for_inputs(node, camera_client, args, needs_live_rgb=needs_live_rgb):
            node.get_logger().error("Timed out waiting for required CameraInfo/TF/RGB inputs.")
            return 1

        camera_info = camera_client.latest_camera_info
        if camera_info is None:
            raise RuntimeError("CameraInfo disappeared before planning")
        camera_pose = camera_client.lookup_camera_pose(
            world_frame=args.world_frame,
            camera_frame=args.camera_frame,
            timeout_sec=args.lookup_timeout,
        )

        image_rgb = image_from_inputs(camera_client, args)
        detections, yoloe_ran = run_yoloe_if_needed(image_rgb, args)
        if not detections:
            node.get_logger().warning("No segmented object was detected.")
            save_result_json(
                result_json_path,
                args,
                detections,
                None,
                None,
                None,
                yoloe_ran,
                camera_pose,
            )
            print(f"result json saved         : {result_json_path}")
            return 2

        reference_input_xyz = reference_xyz_from_args(args)
        reference_aligned_xyz, reference_input_frame, reference_aligned_frame = (
            align_reference_to_planning_frame(camera_client, reference_input_xyz, args)
        )

        plan = build_picking_plan(
            detection=detections[0],
            image_rgb=image_rgb,
            camera_info=camera_info,
            camera_pose_world=camera_pose,
            args=args,
            reference_input_xyz=reference_input_xyz,
            reference_input_frame=reference_input_frame,
            reference_aligned_xyz=reference_aligned_xyz,
            reference_aligned_frame=reference_aligned_frame,
        )
        saved_overlay = draw_picking_overlay(image_rgb, detections[0], plan, overlay_path)
        saved_mask = save_mask(detections[0], mask_path)
        save_result_json(
            result_json_path,
            args,
            detections,
            plan,
            saved_overlay,
            saved_mask,
            yoloe_ran,
            camera_pose,
        )

        print_plan(plan)
        print(f"overlay saved             : {saved_overlay}")
        if saved_mask is not None:
            print(f"mask saved                : {saved_mask}")
        print(f"result json saved         : {result_json_path}")

        if not maybe_send_pick(node, camera_client, camera_pose, args, plan):
            return 3
        return 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
