#!/usr/bin/env python3
"""Run YOLOE on the current camera image and report object world XYZ."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence

import cv2
import numpy as np


def set_environment_defaults() -> None:
    """Keep this standalone tool on the Isaac/ROS graph by default."""
    os.environ.setdefault("ROS_DOMAIN_ID", "0")
    os.environ.setdefault("ROS_LOCALHOST_ONLY", "0")
    os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
    os.environ.setdefault("ROS_LOG_DIR", "/tmp/ros-log")
    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp")
    try:
        Path(os.environ["ROS_LOG_DIR"]).mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    fastdds_profile = (
        Path.home() / "IsaacSim-ros_workspaces" / "humble_ws" / "fastdds.xml"
    )
    if (
        os.environ.get("RMW_IMPLEMENTATION") == "rmw_fastrtps_cpp"
        and "FASTRTPS_DEFAULT_PROFILES_FILE" not in os.environ
        and fastdds_profile.is_file()
    ):
        os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = str(fastdds_profile)


set_environment_defaults()

try:
    from .camera_world_calibration import (
        CameraWorldCalibration,
        calibrate_camera_translation_from_reference,
        camera_world_calibration_to_dict,
    )
    from .camera_pose_world import load_camera_pose_json
    from .frames import (
        DEFAULT_CAMERA_INFO_TOPIC,
        DEFAULT_DEPTH_TOPIC,
        DEFAULT_RGB_TOPIC,
        DEFAULT_WORLD_FRAME,
        FrameTransform,
        VisionFrameClient,
        format_vec,
        pixel_to_camera_ray,
    )
    from .surface_slice_pick import (
        SurfaceSliceEstimate,
        estimate_surface_slice_world,
        surface_slice_to_dict,
    )
    from .vlm import SegmentationDetection, YoloeSegmentationClient
except ImportError:
    package_root = Path(__file__).resolve().parents[1]
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from vision.camera_world_calibration import (
        CameraWorldCalibration,
        calibrate_camera_translation_from_reference,
        camera_world_calibration_to_dict,
    )
    from vision.camera_pose_world import load_camera_pose_json
    from vision.frames import (
        DEFAULT_CAMERA_INFO_TOPIC,
        DEFAULT_DEPTH_TOPIC,
        DEFAULT_RGB_TOPIC,
        DEFAULT_WORLD_FRAME,
        FrameTransform,
        VisionFrameClient,
        format_vec,
        pixel_to_camera_ray,
    )
    from vision.surface_slice_pick import (
        SurfaceSliceEstimate,
        estimate_surface_slice_world,
        surface_slice_to_dict,
    )
    from vision.vlm import SegmentationDetection, YoloeSegmentationClient

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformException


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YOLOE_26_MODEL = WORKSPACE_ROOT / "yoloe-26s-seg.pt"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "vlm_test"


@dataclass(frozen=True)
class BboxCenterEstimate:
    bbox_center_uv: tuple[float, float]
    depth_center_uv: tuple[float, float]
    depth_m: float
    depth_valid_count: int
    point_camera_xyz_m: np.ndarray
    point_world_xyz_m: np.ndarray


@dataclass(frozen=True)
class WorldCheckResult:
    detection: SegmentationDetection
    detection_index: int
    estimate_mode: str
    estimate: BboxCenterEstimate | SurfaceSliceEstimate
    reference_world_xyz_m: np.ndarray | None
    delta_xyz_m: np.ndarray | None
    abs_delta_xyz_m: np.ndarray | None
    error_norm_m: float | None
    camera_world_calibration: CameraWorldCalibration | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run YOLOE 26 on the current RGB/depth camera view and compare the "
            "object world XYZ with an optional reference world coordinate."
        )
    )
    parser.add_argument("--rgb-topic", default=DEFAULT_RGB_TOPIC)
    parser.add_argument("--depth-topic", default=DEFAULT_DEPTH_TOPIC)
    parser.add_argument("--camera-info-topic", default=DEFAULT_CAMERA_INFO_TOPIC)
    parser.add_argument("--world-frame", default=DEFAULT_WORLD_FRAME)
    parser.add_argument("--camera-frame", default=None)
    parser.add_argument(
        "--camera-pose-json",
        default=None,
        help=(
            "Camera world pose JSON exported by vision.camera_pose_world. "
            "Use this when the Isaac Camera prim moved and ROS TF is stale."
        ),
    )
    parser.add_argument(
        "--camera-world-xyz",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help=(
            "Override only the camera world translation. The rotation still "
            "comes from TF unless --camera-world-quat-xyzw is also provided."
        ),
    )
    parser.add_argument(
        "--camera-world-quat-xyzw",
        nargs=4,
        type=float,
        metavar=("QX", "QY", "QZ", "QW"),
        help="Override the camera world rotation quaternion in xyzw order.",
    )
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--lookup-timeout", type=float, default=0.3)
    parser.add_argument("--warmup-sec", type=float, default=1.0)

    parser.add_argument("--model", default=str(DEFAULT_YOLOE_26_MODEL))
    parser.add_argument("--classes", nargs="+", default=["box"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument(
        "--min-select-conf",
        type=float,
        default=0.10,
        help="Ignore detections below this confidence when auto-selecting a box.",
    )
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=10)
    parser.add_argument(
        "--select-mode",
        choices=("confidence", "image-center", "depth-nearest"),
        default="image-center",
        help="How to choose one detection when YOLOE returns multiple boxes.",
    )
    parser.add_argument(
        "--select-index",
        type=int,
        default=None,
        help="Zero-based detection index. Overrides --select-mode.",
    )

    parser.add_argument(
        "--camera-ray-convention",
        choices=("isaac-y-forward", "isaac-usd", "ros-optical"),
        default="isaac-y-forward",
        help=(
            "Use isaac-y-forward for the current /rgb Camera TF, where local "
            "+Y is depth/forward and local +Z is image-down."
        ),
    )
    parser.add_argument("--depth-window-px", type=int, default=5)
    parser.add_argument("--min-depth-m", type=float, default=0.05)
    parser.add_argument("--max-depth-m", type=float, default=10.0)
    parser.add_argument(
        "--estimate-mode",
        choices=("surface-slice", "bbox-center"),
        default="surface-slice",
        help=(
            "surface-slice converts every valid masked depth pixel to world XYZ, "
            "keeps points within --slice-tolerance-m of the highest world z, "
            "and returns mean x/y plus max z."
        ),
    )
    parser.add_argument("--slice-tolerance-m", type=float, default=0.002)

    parser.add_argument("--asset-world", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--asset-prim-path", default=None)
    parser.add_argument(
        "--asset-usd-file",
        default=None,
        help="Local USD file used with --asset-prim-path outside Isaac Python.",
    )

    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--save-overlay", default=None)
    parser.add_argument("--save-json", default=None)
    return parser.parse_args(remove_ros_args()[1:])


def resolve_output_dir(path_text: str | Path) -> Path:
    output_dir = Path(path_text).expanduser()
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def safe_filename_part(value: object, fallback: str = "value") -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._-")
    return text or fallback


def run_stem(args: argparse.Namespace) -> str:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    model_name = safe_filename_part(Path(args.model).stem, "model")
    class_name = safe_filename_part("_".join(args.classes), "classes")
    return f"main_vision_ver1_{timestamp}_{model_name}_{class_name}"


def output_path(output_dir: Path, requested: str | None, default_name: str) -> Path:
    if requested:
        return output_dir / Path(requested).name
    return output_dir / default_name


def resolve_model_path(model_text: str | Path) -> Path:
    model_path = Path(model_text).expanduser()
    if not model_path.is_absolute():
        model_path = Path.cwd() / model_path
    return model_path


def find_yolo_text_encoder_dir(model_path: Path) -> Path | None:
    candidates = [
        Path.cwd(),
        model_path.parent,
        WORKSPACE_ROOT,
        Path(__file__).resolve().parents[1],
    ]
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if (resolved / "mobileclip2_b.ts").is_file() or (resolved / "mobileclip_blt.ts").is_file():
            return resolved
    return None


def wait_for_live_inputs(
    node: Node,
    frame_client: VisionFrameClient,
    args: argparse.Namespace,
) -> FrameTransform:
    deadline = time.monotonic() + max(0.1, float(args.timeout))
    warmup_deadline = min(deadline, time.monotonic() + max(0.0, float(args.warmup_sec)))

    while rclpy.ok() and time.monotonic() < warmup_deadline:
        rclpy.spin_once(node, timeout_sec=0.1)

    last_tf_error: str | None = None
    while rclpy.ok() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if (
            frame_client.latest_rgb is None
            or frame_client.latest_depth is None
            or frame_client.latest_camera_info is None
        ):
            continue
        try:
            return frame_client.get_rgb_camera_pose_in_world(
                world_frame=args.world_frame,
                rgb_frame=args.camera_frame,
                timeout_sec=args.lookup_timeout,
            )
        except TransformException as exc:
            last_tf_error = str(exc)

    missing = []
    if frame_client.latest_rgb is None:
        missing.append(f"RGB({args.rgb_topic})")
    if frame_client.latest_depth is None:
        missing.append(f"Depth({args.depth_topic})")
    if frame_client.latest_camera_info is None:
        missing.append(f"CameraInfo({args.camera_info_topic})")
    if last_tf_error is not None:
        source_frame = args.camera_frame or frame_client.get_rgb_frame()
        missing.append(f"TF({args.world_frame}<-{source_frame}: {last_tf_error})")
    if not missing:
        missing.append("live inputs")
    raise RuntimeError("Timed out waiting for " + ", ".join(missing))


def resolve_camera_pose_world(
    camera_pose_world: FrameTransform,
    args: argparse.Namespace,
) -> tuple[FrameTransform, FrameTransform | None, str]:
    """Resolve the Camera world pose used for RGB-D to world conversion."""

    raw_tf_camera_pose_world = None
    pose_source = "tf"
    pose = camera_pose_world

    if args.camera_pose_json:
        pose = load_camera_pose_json(args.camera_pose_json)
        raw_tf_camera_pose_world = camera_pose_world
        pose_source = "pose_json"

    if args.camera_world_xyz is None and args.camera_world_quat_xyzw is None:
        return pose, raw_tf_camera_pose_world, pose_source

    translation = (
        tuple(float(value) for value in args.camera_world_xyz)
        if args.camera_world_xyz is not None
        else pose.translation_m
    )
    quaternion = (
        tuple(float(value) for value in args.camera_world_quat_xyzw)
        if args.camera_world_quat_xyzw is not None
        else pose.quaternion_xyzw
    )
    quat_arr = np.asarray(quaternion, dtype=np.float64).reshape(4)
    quat_norm = float(np.linalg.norm(quat_arr))
    if quat_norm <= 1e-12:
        raise RuntimeError("--camera-world-quat-xyzw must not be a zero quaternion")
    quat_arr = quat_arr / quat_norm

    return (
        FrameTransform(
            target_frame=pose.target_frame,
            source_frame=pose.source_frame,
            stamp_sec=pose.stamp_sec,
            translation_m=tuple(float(value) for value in translation),
            quaternion_xyzw=tuple(float(value) for value in quat_arr),
        ),
        raw_tf_camera_pose_world or camera_pose_world,
        "manual_override" if pose_source == "tf" else f"{pose_source}+manual_override",
    )


def depth_image_to_meters(depth_raw: np.ndarray, encoding: str) -> np.ndarray:
    depth = np.asarray(depth_raw)
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    if encoding in ("16UC1", "mono16"):
        return depth.astype(np.float32) / 1000.0
    return depth.astype(np.float32)


def bbox_center_uv(detection: SegmentationDetection) -> tuple[float, float]:
    x1, y1, x2, y2 = detection.bbox_xyxy
    return (0.5 * (float(x1) + float(x2)), 0.5 * (float(y1) + float(y2)))


def scale_uv_between_images(
    uv: Sequence[float],
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
) -> tuple[float, float]:
    u, v = np.asarray(uv, dtype=np.float64).reshape(2)
    if source_width <= 0 or source_height <= 0:
        raise RuntimeError("source image size must be positive")
    return (
        float(u) * float(target_width) / float(source_width),
        float(v) * float(target_height) / float(source_height),
    )


def sample_depth_median(
    depth_m: np.ndarray,
    uv: Sequence[float],
    window_px: int,
    min_depth_m: float,
    max_depth_m: float,
) -> tuple[float, int]:
    height, width = depth_m.shape[:2]
    u, v = np.asarray(uv, dtype=np.float64).reshape(2)
    center_x = int(round(float(u)))
    center_y = int(round(float(v)))
    radius = max(0, int(window_px) // 2)

    x1 = max(0, center_x - radius)
    x2 = min(width, center_x + radius + 1)
    y1 = max(0, center_y - radius)
    y2 = min(height, center_y + radius + 1)
    if x1 >= x2 or y1 >= y2:
        raise RuntimeError(f"bbox center depth uv is outside depth image: {format_vec(uv)}")

    patch = depth_m[y1:y2, x1:x2]
    valid = patch[np.isfinite(patch)]
    valid = valid[(valid >= float(min_depth_m)) & (valid <= float(max_depth_m))]
    if valid.size == 0:
        raise RuntimeError(
            "No valid depth around bbox center "
            f"uv={format_vec(uv)} window_px={window_px} "
            f"range=[{min_depth_m}, {max_depth_m}]"
        )
    return float(np.median(valid)), int(valid.size)


def choose_detection(
    detections: Sequence[SegmentationDetection],
    args: argparse.Namespace,
    depth_m: np.ndarray,
    image_width: int,
    image_height: int,
) -> tuple[int, SegmentationDetection]:
    if not detections:
        raise RuntimeError("No detections to choose from")

    if args.select_index is not None:
        index = int(args.select_index)
        if index < 0 or index >= len(detections):
            raise RuntimeError(
                f"--select-index {index} is out of range for {len(detections)} detections"
            )
        return index, detections[index]

    min_select_conf = float(getattr(args, "min_select_conf", 0.0) or 0.0)
    setattr(args, "selection_fallback_reason", None)
    candidates = [
        (index, detection)
        for index, detection in enumerate(detections)
        if float(detection.confidence) >= min_select_conf
    ]
    if not candidates:
        fallback = max(enumerate(detections), key=lambda item: float(item[1].confidence))
        setattr(
            args,
            "selection_fallback_reason",
            "no_detection_meets_min_select_conf; selected_highest_confidence",
        )
        return fallback

    mode = str(args.select_mode)
    if mode == "confidence":
        return max(candidates, key=lambda item: float(item[1].confidence))

    if mode == "image-center":
        target = np.array([0.5 * float(image_width), 0.5 * float(image_height)], dtype=np.float64)
        return min(
            candidates,
            key=lambda item: float(np.linalg.norm(np.asarray(item[1].mask_center_uv) - target)),
        )

    if mode == "depth-nearest":
        depth_height, depth_width = depth_m.shape[:2]
        depth_candidates = []
        for index, detection in candidates:
            depth_uv = scale_uv_between_images(
                bbox_center_uv(detection),
                source_width=image_width,
                source_height=image_height,
                target_width=depth_width,
                target_height=depth_height,
            )
            try:
                depth_value, _ = sample_depth_median(
                    depth_m=depth_m,
                    uv=depth_uv,
                    window_px=args.depth_window_px,
                    min_depth_m=args.min_depth_m,
                    max_depth_m=args.max_depth_m,
                )
            except RuntimeError:
                continue
            depth_candidates.append((depth_value, index, detection))
        if not depth_candidates:
            raise RuntimeError("No detection has valid depth for --select-mode depth-nearest")
        _, index, detection = min(depth_candidates, key=lambda item: item[0])
        return index, detection

    raise RuntimeError(f"Unsupported --select-mode {mode!r}")


def pixel_depth_to_camera_point(
    uv: Sequence[float],
    depth_m: float,
    camera_info: CameraInfo,
    image_width: int,
    image_height: int,
    camera_ray_convention: str,
) -> np.ndarray:
    ray = pixel_to_camera_ray(
        uv=uv,
        camera_info=camera_info,
        image_width=int(image_width),
        image_height=int(image_height),
        camera_ray_convention=camera_ray_convention,
    )
    return np.asarray(ray, dtype=np.float64) * float(depth_m)


def estimate_bbox_center_world(
    detection: SegmentationDetection,
    depth_m: np.ndarray,
    camera_info: CameraInfo,
    camera_pose_world: FrameTransform,
    args: argparse.Namespace,
    image_width: int,
    image_height: int,
) -> BboxCenterEstimate:
    center_uv = bbox_center_uv(detection)
    depth_height, depth_width = depth_m.shape[:2]
    depth_uv = scale_uv_between_images(
        center_uv,
        source_width=image_width,
        source_height=image_height,
        target_width=depth_width,
        target_height=depth_height,
    )
    center_depth_m, valid_count = sample_depth_median(
        depth_m=depth_m,
        uv=depth_uv,
        window_px=args.depth_window_px,
        min_depth_m=args.min_depth_m,
        max_depth_m=args.max_depth_m,
    )
    point_camera = pixel_depth_to_camera_point(
        uv=center_uv,
        depth_m=center_depth_m,
        camera_info=camera_info,
        image_width=image_width,
        image_height=image_height,
        camera_ray_convention=args.camera_ray_convention,
    )
    point_world = camera_pose_world.transform_point(point_camera)
    return BboxCenterEstimate(
        bbox_center_uv=(float(center_uv[0]), float(center_uv[1])),
        depth_center_uv=(float(depth_uv[0]), float(depth_uv[1])),
        depth_m=center_depth_m,
        depth_valid_count=valid_count,
        point_camera_xyz_m=point_camera,
        point_world_xyz_m=point_world,
    )


def run_yoloe(image_rgb: np.ndarray, args: argparse.Namespace) -> list[SegmentationDetection]:
    model_path = resolve_model_path(args.model)
    segmenter = YoloeSegmentationClient(
        model_path=model_path,
        classes=args.classes,
        device=args.device,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
    )
    text_encoder_dir = find_yolo_text_encoder_dir(model_path)
    if text_encoder_dir is None:
        return segmenter.detect(image_rgb)

    previous_cwd = Path.cwd()
    try:
        os.chdir(text_encoder_dir)
        return segmenter.detect(image_rgb)
    finally:
        os.chdir(previous_cwd)


def get_reference_world_from_args(args: argparse.Namespace) -> np.ndarray | None:
    if args.asset_world is not None:
        return np.asarray(args.asset_world, dtype=np.float64).reshape(3)
    if args.asset_prim_path and args.asset_usd_file:
        return get_prim_world_bbox_center_from_usd_file(args.asset_usd_file, args.asset_prim_path)
    if args.asset_prim_path:
        return get_prim_world_bbox_center_from_isaac_stage(args.asset_prim_path)
    return None


def get_prim_world_bbox_center_from_usd_file(usd_file: str | Path, prim_path: str) -> np.ndarray:
    try:
        from pxr import Usd, UsdGeom
    except Exception as exc:
        raise RuntimeError(
            "--asset-usd-file requires pxr/usd-core, or run inside Isaac Python."
        ) from exc

    stage_path = Path(usd_file).expanduser()
    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD file: {stage_path}")
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Prim not found in {stage_path}: {prim_path}")
    return compute_prim_world_bbox_center(prim, Usd, UsdGeom)


def get_prim_world_bbox_center_from_isaac_stage(prim_path: str) -> np.ndarray:
    try:
        import omni.usd
        from pxr import Usd, UsdGeom
    except Exception as exc:
        raise RuntimeError(
            "--asset-prim-path without --asset-usd-file requires Isaac/Omniverse Python. "
            "Use --asset-world X Y Z from a normal ROS Python terminal."
        ) from exc

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No active USD stage is available")
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Prim not found: {prim_path}")
    return compute_prim_world_bbox_center(prim, Usd, UsdGeom)


def compute_prim_world_bbox_center(prim: Any, Usd: Any, UsdGeom: Any) -> np.ndarray:
    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
        useExtentsHint=True,
    )
    bbox = bbox_cache.ComputeWorldBound(prim).ComputeAlignedBox()
    bbox_min = np.asarray(bbox.GetMin(), dtype=np.float64)
    bbox_max = np.asarray(bbox.GetMax(), dtype=np.float64)
    bbox_invalid = (
        not np.all(np.isfinite(bbox_min))
        or not np.all(np.isfinite(bbox_max))
        or np.any(bbox_max < bbox_min)
        or np.any(np.abs(bbox_min) > 1e20)
        or np.any(np.abs(bbox_max) > 1e20)
    )
    if bbox_invalid:
        raise RuntimeError(
            "Invalid USD bbox. If this is an offline USD check, referenced/payload "
            "assets may be unavailable locally; run inside Isaac or use --asset-world."
        )
    return 0.5 * (bbox_min + bbox_max)


def build_result(
    detection: SegmentationDetection,
    detection_index: int,
    estimate_mode: str,
    estimate: BboxCenterEstimate | SurfaceSliceEstimate,
    reference_world_xyz: np.ndarray | None,
    camera_pose_world: FrameTransform,
) -> WorldCheckResult:
    delta = None
    abs_delta = None
    norm = None
    predicted_world = estimate_world_xyz(estimate)
    calibration = None
    if reference_world_xyz is not None:
        reference = np.asarray(reference_world_xyz, dtype=np.float64).reshape(3)
        delta = predicted_world - reference
        abs_delta = np.abs(delta)
        norm = float(np.linalg.norm(delta))
        calibration = calibrate_camera_translation_from_reference(
            camera_pose_world=camera_pose_world,
            point_camera_xyz_m=estimate_camera_xyz(estimate),
            reference_world_xyz_m=reference,
        )
    return WorldCheckResult(
        detection=detection,
        detection_index=int(detection_index),
        estimate_mode=str(estimate_mode),
        estimate=estimate,
        reference_world_xyz_m=reference_world_xyz,
        delta_xyz_m=delta,
        abs_delta_xyz_m=abs_delta,
        error_norm_m=norm,
        camera_world_calibration=calibration,
    )


def array_to_list(values: Sequence[float] | np.ndarray | None) -> list[float] | None:
    if values is None:
        return None
    return [float(value) for value in np.asarray(values, dtype=np.float64).reshape(-1)]


def detection_to_dict(detection: SegmentationDetection) -> dict[str, object]:
    data: dict[str, object] = {
        "label": detection.label,
        "confidence": float(detection.confidence),
        "class_id": int(detection.class_id),
        "bbox_xyxy": [float(value) for value in detection.bbox_xyxy],
        "bbox_center_uv": list(bbox_center_uv(detection)),
        "mask_center_uv": [float(value) for value in detection.mask_center_uv],
        "mask_area_px": int(detection.mask_area_px),
    }
    if detection.polygon_xy is not None:
        data["polygon_xy"] = np.asarray(detection.polygon_xy, dtype=float).tolist()
    return data


def estimate_world_xyz(estimate: BboxCenterEstimate | SurfaceSliceEstimate) -> np.ndarray:
    if isinstance(estimate, SurfaceSliceEstimate):
        return estimate.pick_world_xyz_m
    return estimate.point_world_xyz_m


def estimate_camera_xyz(estimate: BboxCenterEstimate | SurfaceSliceEstimate) -> np.ndarray:
    if isinstance(estimate, SurfaceSliceEstimate):
        return estimate.pick_camera_xyz_m
    return estimate.point_camera_xyz_m


def transform_to_dict(transform: FrameTransform) -> dict[str, object]:
    rotation = transform.rotation_matrix
    return {
        "target_frame": transform.target_frame,
        "source_frame": transform.source_frame,
        "stamp_sec": transform.stamp_sec,
        "xyz_m": array_to_list(transform.translation_m),
        "quaternion_xyzw": array_to_list(transform.quaternion_xyzw),
        "rpy_deg": array_to_list(transform.rpy_deg),
        "rotation_matrix": rotation.tolist(),
        "camera_axes_world": {
            "local_x": array_to_list(rotation[:, 0]),
            "local_y": array_to_list(rotation[:, 1]),
            "local_z": array_to_list(rotation[:, 2]),
        },
    }


def bbox_estimate_to_dict(estimate: BboxCenterEstimate) -> dict[str, object]:
    return {
        "bbox_center_uv": list(estimate.bbox_center_uv),
        "depth_center_uv": list(estimate.depth_center_uv),
        "depth_m": estimate.depth_m,
        "depth_valid_count": estimate.depth_valid_count,
        "point_camera_xyz_m": array_to_list(estimate.point_camera_xyz_m),
        "point_world_xyz_m": array_to_list(estimate.point_world_xyz_m),
    }


def result_to_dict(result: WorldCheckResult | None) -> dict[str, object] | None:
    if result is None:
        return None
    estimate = result.estimate
    bbox_estimate = None
    surface_estimate = None
    if isinstance(estimate, SurfaceSliceEstimate):
        surface_estimate = surface_slice_to_dict(estimate)
    else:
        bbox_estimate = bbox_estimate_to_dict(estimate)
    calibration = result.camera_world_calibration
    return {
        "selected_detection_index": int(result.detection_index),
        "selected_detection": detection_to_dict(result.detection),
        "estimate_mode": result.estimate_mode,
        "bbox_center_estimate": bbox_estimate,
        "surface_slice_estimate": surface_estimate,
        "predicted_object_world_xyz_m": array_to_list(estimate_world_xyz(result.estimate)),
        "predicted_object_world_xyz_m_calibrated": (
            array_to_list(calibration.calibrated_predicted_world_xyz_m)
            if calibration is not None
            else None
        ),
        "reference_world_xyz_m": array_to_list(result.reference_world_xyz_m),
        "delta_xyz_m": array_to_list(result.delta_xyz_m),
        "abs_delta_xyz_m": array_to_list(result.abs_delta_xyz_m),
        "error_norm_m": result.error_norm_m,
        "camera_world_calibration": camera_world_calibration_to_dict(calibration),
    }


def save_result_json(
    output: Path,
    args: argparse.Namespace,
    image_rgb: np.ndarray,
    rgb_msg: Image,
    depth_msg: Image,
    camera_info: CameraInfo,
    camera_pose_world: FrameTransform,
    raw_tf_camera_pose_world: FrameTransform | None,
    camera_pose_world_source: str,
    detections: Sequence[SegmentationDetection],
    result: WorldCheckResult | None,
    overlay_path: Path,
) -> Path:
    image_height, image_width = image_rgb.shape[:2]
    result_dict = result_to_dict(result)
    calibration = result.camera_world_calibration if result is not None else None
    status = "ok" if result is not None else "no_detection"
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": status,
        "world_frame": args.world_frame,
        "camera_frame_arg": args.camera_frame,
        "rgb_topic": args.rgb_topic,
        "depth_topic": args.depth_topic,
        "camera_info_topic": args.camera_info_topic,
        "camera_ray_convention": args.camera_ray_convention,
        "camera_pose_world_source": camera_pose_world_source,
        "camera_pose_world": transform_to_dict(camera_pose_world),
        "camera_pose_world_raw_tf": (
            transform_to_dict(raw_tf_camera_pose_world)
            if raw_tf_camera_pose_world is not None
            else None
        ),
        "camera_world_xyz_override": array_to_list(args.camera_world_xyz),
        "camera_world_quat_xyzw_override": array_to_list(args.camera_world_quat_xyzw),
        "camera_pose_world_calibrated_from_reference": (
            transform_to_dict(calibration.calibrated_camera_pose_world)
            if calibration is not None
            else None
        ),
        "camera_world_calibration": camera_world_calibration_to_dict(calibration),
        "message_frames": {
            "rgb_frame_id": rgb_msg.header.frame_id,
            "depth_frame_id": depth_msg.header.frame_id,
            "camera_info_frame_id": camera_info.header.frame_id,
        },
        "camera_info": {
            "width": int(camera_info.width),
            "height": int(camera_info.height),
            "k": [float(value) for value in camera_info.k],
            "d": [float(value) for value in camera_info.d],
            "r": [float(value) for value in camera_info.r],
            "p": [float(value) for value in camera_info.p],
            "distortion_model": camera_info.distortion_model,
        },
        "image_size_wh": [int(image_width), int(image_height)],
        "depth_size_wh": [int(depth_msg.width), int(depth_msg.height)],
        "depth_encoding": depth_msg.encoding,
        "depth_window_px": int(args.depth_window_px),
        "min_depth_m": float(args.min_depth_m),
        "max_depth_m": float(args.max_depth_m),
        "estimate_mode": args.estimate_mode,
        "slice_tolerance_m": float(args.slice_tolerance_m),
        "model": str(args.model),
        "classes": list(args.classes),
        "imgsz": int(args.imgsz),
        "conf": float(args.conf),
        "min_select_conf": float(args.min_select_conf),
        "qualified_detection_count": int(
            sum(float(item.confidence) >= float(args.min_select_conf) for item in detections)
        ),
        "iou": float(args.iou),
        "max_det": int(args.max_det),
        "select_mode": args.select_mode,
        "select_index": args.select_index,
        "selection_error": getattr(args, "selection_error", None),
        "selection_fallback_reason": getattr(args, "selection_fallback_reason", None),
        "asset_world": args.asset_world,
        "asset_prim_path": args.asset_prim_path,
        "asset_usd_file": args.asset_usd_file,
        "detection_count": int(len(detections)),
        "detections": [detection_to_dict(item) for item in detections],
        "selected_result": result_dict,
        "selected_label": (
            result.detection.label if result is not None else None
        ),
        "predicted_object_world_xyz_m": (
            array_to_list(estimate_world_xyz(result.estimate)) if result is not None else None
        ),
        "predicted_object_world_xyz_m_calibrated": (
            array_to_list(calibration.calibrated_predicted_world_xyz_m)
            if calibration is not None
            else None
        ),
        "camera_to_world_translation_delta_m": (
            array_to_list(calibration.translation_delta_m)
            if calibration is not None
            else None
        ),
        "camera_to_world_calibration_residual_norm_m": (
            float(calibration.residual_norm_m) if calibration is not None else None
        ),
        "max_world_z_m": (
            float(result.estimate.max_world_z_m)
            if result is not None and isinstance(result.estimate, SurfaceSliceEstimate)
            else None
        ),
        "surface_slice_point_count": (
            int(result.estimate.surface_slice_point_count)
            if result is not None and isinstance(result.estimate, SurfaceSliceEstimate)
            else None
        ),
        "valid_mask_point_count": (
            int(result.estimate.valid_mask_point_count)
            if result is not None and isinstance(result.estimate, SurfaceSliceEstimate)
            else None
        ),
        "overlay_path": str(overlay_path),
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def save_debug_overlay(
    image_rgb: np.ndarray,
    detections: Sequence[SegmentationDetection],
    result: WorldCheckResult | None,
    output: Path,
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas = np.asarray(image_rgb).copy()[:, :, :3]
    overlay = canvas.copy()

    for detection in detections:
        if detection.mask is None:
            continue
        mask = np.asarray(detection.mask) > 0
        overlay[mask] = np.array((255, 90, 90), dtype=np.uint8)
    canvas = cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0.0)

    selected_detection = result.detection if result is not None else None
    for detection in detections:
        selected = detection is selected_detection
        color = (255, 80, 80) if selected else (160, 160, 160)
        thickness = 2 if selected else 1
        x1, y1, x2, y2 = [int(round(value)) for value in detection.bbox_xyxy]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        mask_u, mask_v = [int(round(value)) for value in detection.mask_center_uv]
        cv2.drawMarker(
            canvas,
            (mask_u, mask_v),
            (80, 160, 255),
            cv2.MARKER_TILTED_CROSS,
            18,
            2,
        )
        center_u, center_v = [int(round(value)) for value in bbox_center_uv(detection)]
        cv2.circle(canvas, (center_u, center_v), 5, (80, 240, 120), -1)

        label = f"{detection.label} {detection.confidence:.2f}"
        cv2.putText(
            canvas,
            label,
            (max(0, x1), max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    if result is not None:
        if isinstance(result.estimate, SurfaceSliceEstimate):
            marker_uv = result.estimate.pick_image_uv
        else:
            marker_uv = result.estimate.bbox_center_uv
        u, v = [int(round(value)) for value in marker_uv]
        cv2.drawMarker(canvas, (u, v), (80, 240, 120), cv2.MARKER_CROSS, 24, 2)

    cv2.imwrite(str(output), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return output


def print_summary(
    camera_pose_world: FrameTransform,
    raw_tf_camera_pose_world: FrameTransform | None,
    camera_pose_world_source: str,
    detections: Sequence[SegmentationDetection],
    result: WorldCheckResult | None,
    overlay_path: Path,
    json_path: Path,
) -> None:
    xyz, rpy = camera_pose_world.xyz_rpy_deg()
    print("========== main_vision_ver1 YOLOE world check ==========")
    print(f"camera frame              : {camera_pose_world.source_frame}")
    print(f"world frame               : {camera_pose_world.target_frame}")
    print(f"camera pose source        : {camera_pose_world_source}")
    if raw_tf_camera_pose_world is not None:
        raw_xyz, raw_rpy = raw_tf_camera_pose_world.xyz_rpy_deg()
        print(f"raw TF camera xyz [m]     : {format_vec(raw_xyz)}")
        print(f"raw TF camera rpy [deg]   : {format_vec(raw_rpy)}")
    print(f"camera world xyz [m]      : {format_vec(xyz)}")
    print(f"camera rpy [deg]          : {format_vec(rpy)}")
    print(f"segmentation count        : {len(detections)}")
    if result is not None:
        detection = result.detection
        estimate = result.estimate
        print(f"selected detection index  : {result.detection_index}")
        print(f"selected label/conf       : {detection.label} / {detection.confidence:.4f}")
        print(f"estimate mode             : {result.estimate_mode}")
        print(f"bbox xyxy [px]            : {format_vec(detection.bbox_xyxy)}")
        print(f"mask center uv [px]       : {format_vec(detection.mask_center_uv)}")
        if isinstance(estimate, SurfaceSliceEstimate):
            print(f"surface pick uv [px]      : {format_vec(estimate.pick_image_uv)}")
            print(f"max world z [m]           : {estimate.max_world_z_m:.6f}")
            print(f"slice tolerance [m]       : {estimate.slice_tolerance_m:.6f}")
            print(f"surface slice count       : {estimate.surface_slice_point_count}")
            print(f"valid mask depth count    : {estimate.valid_mask_point_count}")
        else:
            print(f"bbox center uv [px]       : {format_vec(estimate.bbox_center_uv)}")
            print(f"depth sample uv [px]      : {format_vec(estimate.depth_center_uv)}")
            print(f"depth median [m]          : {estimate.depth_m:.6f}")
            print(f"depth valid count         : {estimate.depth_valid_count}")
        print(f"object camera xyz [m]     : {format_vec(estimate_camera_xyz(estimate))}")
        print(f"object world xyz [m]      : {format_vec(estimate_world_xyz(estimate))}")
        if result.reference_world_xyz_m is not None:
            print(f"reference world xyz [m]   : {format_vec(result.reference_world_xyz_m)}")
            print(f"delta xyz [m]             : {format_vec(result.delta_xyz_m)}")
            print(f"abs delta xyz [m]         : {format_vec(result.abs_delta_xyz_m)}")
            print(f"error norm [m]            : {result.error_norm_m:.6f}")
            calibration = result.camera_world_calibration
            if calibration is not None:
                calib_xyz, calib_rpy = calibration.calibrated_camera_pose_world.xyz_rpy_deg()
                print(f"calib camera world xyz [m]: {format_vec(calib_xyz)}")
                print(f"calib camera rpy [deg]    : {format_vec(calib_rpy)}")
                print(f"cam world delta [m]       : {format_vec(calibration.translation_delta_m)}")
                print(
                    "calib object world xyz [m]: "
                    f"{format_vec(calibration.calibrated_predicted_world_xyz_m)}"
                )
                print(f"calib residual norm [m]   : {calibration.residual_norm_m:.9f}")
        else:
            print("reference world xyz [m]   : not provided")
            print("delta/error               : skipped")
    print(f"overlay saved             : {overlay_path}")
    print(f"result json saved         : {json_path}")
    print("=======================================================")


def main() -> int:
    args = parse_args()
    args.model = str(resolve_model_path(args.model))
    output_dir = resolve_output_dir(args.output_dir)
    stem = run_stem(args)
    overlay_path = output_path(output_dir, args.save_overlay, f"{stem}_overlay.png")
    json_path = output_path(output_dir, args.save_json, f"{stem}_result.json")

    try:
        reference_world_xyz = get_reference_world_from_args(args)
    except Exception as exc:
        print(f"[ERROR] failed to resolve reference world coordinate: {exc}", file=sys.stderr)
        return 1

    if not rclpy.ok():
        rclpy.init()
    node = Node("main_vision_ver1")
    frame_client = VisionFrameClient(
        node,
        camera_info_topic=args.camera_info_topic,
        rgb_topic=args.rgb_topic,
        depth_topic=args.depth_topic,
    )
    bridge = CvBridge()

    try:
        camera_pose_world_tf = wait_for_live_inputs(node, frame_client, args)
        camera_pose_world, raw_tf_camera_pose_world, camera_pose_world_source = resolve_camera_pose_world(
            camera_pose_world_tf,
            args,
        )
        rgb_msg = frame_client.latest_rgb
        depth_msg = frame_client.latest_depth
        camera_info = frame_client.latest_camera_info
        if rgb_msg is None or depth_msg is None or camera_info is None:
            raise RuntimeError("Live RGB/depth/CameraInfo inputs disappeared")

        image_rgb = bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="rgb8")
        depth_raw = bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        depth_m = depth_image_to_meters(depth_raw, depth_msg.encoding)

        detections = run_yoloe(image_rgb, args)
        if not detections:
            saved_overlay = save_debug_overlay(image_rgb, detections, None, overlay_path)
            saved_json = save_result_json(
                json_path,
                args,
                image_rgb,
                rgb_msg,
                depth_msg,
                camera_info,
                camera_pose_world,
                raw_tf_camera_pose_world,
                camera_pose_world_source,
                detections,
                None,
                saved_overlay,
            )
            print_summary(
                camera_pose_world,
                raw_tf_camera_pose_world,
                camera_pose_world_source,
                detections,
                None,
                saved_overlay,
                saved_json,
            )
            node.get_logger().warning("No YOLOE detection was found.")
            return 2

        image_height, image_width = image_rgb.shape[:2]
        try:
            selected_index, selected_detection = choose_detection(
                detections=detections,
                args=args,
                depth_m=depth_m,
                image_width=int(image_width),
                image_height=int(image_height),
            )
        except RuntimeError as exc:
            setattr(args, "selection_error", str(exc))
            saved_overlay = save_debug_overlay(image_rgb, detections, None, overlay_path)
            saved_json = save_result_json(
                json_path,
                args,
                image_rgb,
                rgb_msg,
                depth_msg,
                camera_info,
                camera_pose_world,
                raw_tf_camera_pose_world,
                camera_pose_world_source,
                detections,
                None,
                saved_overlay,
            )
            print_summary(
                camera_pose_world,
                raw_tf_camera_pose_world,
                camera_pose_world_source,
                detections,
                None,
                saved_overlay,
                saved_json,
            )
            node.get_logger().error(str(exc))
            return 2
        if args.estimate_mode == "surface-slice":
            if selected_detection.mask is None:
                raise RuntimeError("selected detection has no segmentation mask")
            estimate = estimate_surface_slice_world(
                image_rgb=image_rgb,
                depth_m=depth_m,
                mask=selected_detection.mask,
                camera_info=camera_info,
                camera_pose_world=camera_pose_world,
                min_depth_m=args.min_depth_m,
                max_depth_m=args.max_depth_m,
                slice_tolerance_m=args.slice_tolerance_m,
                camera_ray_convention=args.camera_ray_convention,
            )
        else:
            estimate = estimate_bbox_center_world(
                detection=selected_detection,
                depth_m=depth_m,
                camera_info=camera_info,
                camera_pose_world=camera_pose_world,
                args=args,
                image_width=int(image_width),
                image_height=int(image_height),
            )
        result = build_result(
            selected_detection,
            selected_index,
            args.estimate_mode,
            estimate,
            reference_world_xyz,
            camera_pose_world,
        )
        saved_overlay = save_debug_overlay(image_rgb, detections, result, overlay_path)
        saved_json = save_result_json(
            json_path,
            args,
            image_rgb,
            rgb_msg,
            depth_msg,
            camera_info,
            camera_pose_world,
            raw_tf_camera_pose_world,
            camera_pose_world_source,
            detections,
            result,
            saved_overlay,
        )
        print_summary(
            camera_pose_world,
            raw_tf_camera_pose_world,
            camera_pose_world_source,
            detections,
            result,
            saved_overlay,
            saved_json,
        )
        return 0
    except Exception as exc:
        node.get_logger().error(str(exc))
        return 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
