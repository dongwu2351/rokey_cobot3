#!/usr/bin/env python3
"""Box segmentation and RGB-D world-coordinate estimation module."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Protocol, Sequence

import cv2
import numpy as np

try:
    from .camera_pose_world import camera_pose_from_active_stage, load_camera_pose_json
    from .camera_world_calibration import (
        CameraWorldCalibration,
        calibrate_camera_translation_from_reference,
        camera_world_calibration_to_dict,
    )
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
    from .surface_slice_size import (
        SurfaceSliceSizeMeasurement,
        measure_surface_slice_size_world,
        surface_slice_size_to_dict,
    )
    from .vlm import SegmentationDetection, YoloeSegmentationClient
except ImportError:
    package_root = Path(__file__).resolve().parents[1]
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from vision.camera_pose_world import camera_pose_from_active_stage, load_camera_pose_json
    from vision.camera_world_calibration import (
        CameraWorldCalibration,
        calibrate_camera_translation_from_reference,
        camera_world_calibration_to_dict,
    )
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
    from vision.surface_slice_size import (
        SurfaceSliceSizeMeasurement,
        measure_surface_slice_size_world,
        surface_slice_size_to_dict,
    )
    from vision.vlm import SegmentationDetection, YoloeSegmentationClient


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YOLOE_26_MODEL = WORKSPACE_ROOT / "yoloe-26s-seg.pt"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "vlm_test"


class SegmentationClient(Protocol):
    def detect(self, image_rgb: np.ndarray) -> list[SegmentationDetection]:
        """Return segmentation detections for image_rgb."""


@dataclass(frozen=True)
class BboxCenterEstimate:
    bbox_center_uv: tuple[float, float]
    depth_center_uv: tuple[float, float]
    depth_m: float
    depth_valid_count: int
    point_camera_xyz_m: np.ndarray
    point_world_xyz_m: np.ndarray


@dataclass(frozen=True)
class DetectionSelection:
    selected_index: int
    detection: SegmentationDetection
    min_select_conf: float
    qualified_detection_count: int
    fallback_reason: str | None


@dataclass(frozen=True)
class BoxCoordinateResult:
    """Final output from image/depth/mask based box coordinate estimation."""

    detections: list[SegmentationDetection]
    selection: DetectionSelection
    estimate_mode: str
    estimate: BboxCenterEstimate | SurfaceSliceEstimate
    predicted_object_world_xyz_m: np.ndarray
    predicted_object_camera_xyz_m: np.ndarray
    reference_world_xyz_m: np.ndarray | None = None
    delta_xyz_m: np.ndarray | None = None
    abs_delta_xyz_m: np.ndarray | None = None
    error_norm_m: float | None = None
    camera_world_calibration: CameraWorldCalibration | None = None
    surface_slice_size_measurement: SurfaceSliceSizeMeasurement | None = None
    camera_ray_convention: str = "isaac-y-forward"
    depth_window_px: int = 5
    min_depth_m: float = 0.05
    max_depth_m: float = 10.0
    slice_tolerance_m: float = 0.002


@dataclass(frozen=True)
class LiveBoxCoordinateResult:
    """One-shot ROS camera capture plus box coordinate estimate."""

    image_rgb: np.ndarray
    depth_m: np.ndarray
    camera_info: object
    camera_pose_world: FrameTransform
    raw_tf_camera_pose_world: FrameTransform | None
    camera_pose_world_source: str
    rgb_msg: object
    depth_msg: object
    result: BoxCoordinateResult


def set_environment_defaults() -> None:
    """Keep standalone vision tools on the same ROS/Isaac graph by default."""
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

    fastdds_profile = Path.home() / "IsaacSim-ros_workspaces" / "humble_ws" / "fastdds.xml"
    if (
        os.environ.get("RMW_IMPLEMENTATION") == "rmw_fastrtps_cpp"
        and "FASTRTPS_DEFAULT_PROFILES_FILE" not in os.environ
        and fastdds_profile.is_file()
    ):
        os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = str(fastdds_profile)


set_environment_defaults()


def array_to_list(values: Sequence[float] | np.ndarray | None) -> list[float] | None:
    if values is None:
        return None
    return [float(value) for value in np.asarray(values, dtype=np.float64).reshape(-1)]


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


def make_yoloe_segmenter(
    model_path: str | Path = DEFAULT_YOLOE_26_MODEL,
    classes: Sequence[str] = ("box",),
    device: str | None = None,
    imgsz: int = 1280,
    conf: float = 0.001,
    iou: float = 0.7,
    max_det: int = 10,
) -> YoloeSegmentationClient:
    return YoloeSegmentationClient(
        model_path=resolve_model_path(model_path),
        classes=list(classes),
        device=device,
        imgsz=int(imgsz),
        conf=float(conf),
        iou=float(iou),
        max_det=int(max_det),
    )


def detect_boxes(
    image_rgb: np.ndarray,
    segmenter: SegmentationClient | None = None,
    model_path: str | Path = DEFAULT_YOLOE_26_MODEL,
    classes: Sequence[str] = ("box",),
    device: str | None = None,
    imgsz: int = 1280,
    conf: float = 0.001,
    iou: float = 0.7,
    max_det: int = 10,
) -> list[SegmentationDetection]:
    """Detect box masks from an RGB image."""
    client = segmenter or make_yoloe_segmenter(
        model_path=model_path,
        classes=classes,
        device=device,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
    )
    if segmenter is not None:
        return client.detect(image_rgb)

    resolved_model = resolve_model_path(model_path)
    text_encoder_dir = find_yolo_text_encoder_dir(resolved_model)
    if text_encoder_dir is None:
        return client.detect(image_rgb)

    previous_cwd = Path.cwd()
    try:
        os.chdir(text_encoder_dir)
        return client.detect(image_rgb)
    finally:
        os.chdir(previous_cwd)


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


def choose_box_detection(
    detections: Sequence[SegmentationDetection],
    image_width: int,
    image_height: int,
    depth_m: np.ndarray | None = None,
    select_mode: str = "image-center",
    select_index: int | None = None,
    min_select_conf: float = 0.10,
    depth_window_px: int = 5,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
) -> DetectionSelection:
    """Select one box, preferring image-center boxes above min_select_conf."""
    if not detections:
        raise RuntimeError("No box detections")

    threshold = float(min_select_conf or 0.0)
    if select_index is not None:
        index = int(select_index)
        if index < 0 or index >= len(detections):
            raise RuntimeError(f"select_index={index} is out of range for {len(detections)} detections")
        qualified_count = int(sum(float(item.confidence) >= threshold for item in detections))
        return DetectionSelection(
            selected_index=index,
            detection=detections[index],
            min_select_conf=threshold,
            qualified_detection_count=qualified_count,
            fallback_reason=None,
        )

    candidates = [
        (index, detection)
        for index, detection in enumerate(detections)
        if float(detection.confidence) >= threshold
    ]
    fallback_reason = None
    if not candidates:
        candidates = [max(enumerate(detections), key=lambda item: float(item[1].confidence))]
        fallback_reason = "no_detection_meets_min_select_conf; selected_highest_confidence"

    mode = str(select_mode or "image-center")
    if mode == "confidence" or fallback_reason is not None:
        selected_index, selected = max(candidates, key=lambda item: float(item[1].confidence))
    elif mode == "image-center":
        target = np.array([0.5 * float(image_width), 0.5 * float(image_height)], dtype=np.float64)
        selected_index, selected = min(
            candidates,
            key=lambda item: float(np.linalg.norm(np.asarray(item[1].mask_center_uv) - target)),
        )
    elif mode == "depth-nearest":
        if depth_m is None:
            raise RuntimeError("depth_m is required for select_mode='depth-nearest'")
        depth_height, depth_width = depth_m.shape[:2]
        depth_candidates = []
        for index, detection in candidates:
            depth_uv = scale_uv_between_images(
                bbox_center_uv(detection),
                source_width=int(image_width),
                source_height=int(image_height),
                target_width=int(depth_width),
                target_height=int(depth_height),
            )
            try:
                depth_value, _ = sample_depth_median(
                    depth_m=depth_m,
                    uv=depth_uv,
                    window_px=depth_window_px,
                    min_depth_m=min_depth_m,
                    max_depth_m=max_depth_m,
                )
            except RuntimeError:
                continue
            depth_candidates.append((depth_value, index, detection))
        if not depth_candidates:
            raise RuntimeError("No selected box candidate has valid depth")
        _, selected_index, selected = min(depth_candidates, key=lambda item: item[0])
    else:
        raise RuntimeError(f"Unsupported select_mode={mode!r}")

    return DetectionSelection(
        selected_index=int(selected_index),
        detection=selected,
        min_select_conf=threshold,
        qualified_detection_count=int(sum(float(item.confidence) >= threshold for item in detections)),
        fallback_reason=fallback_reason,
    )


def pixel_depth_to_camera_point(
    uv: Sequence[float],
    depth_m: float,
    camera_info: object,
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
    camera_info: object,
    camera_pose_world: FrameTransform,
    image_width: int,
    image_height: int,
    depth_window_px: int = 5,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
    camera_ray_convention: str = "isaac-y-forward",
) -> BboxCenterEstimate:
    center_uv = bbox_center_uv(detection)
    depth_height, depth_width = depth_m.shape[:2]
    depth_uv = scale_uv_between_images(
        center_uv,
        source_width=int(image_width),
        source_height=int(image_height),
        target_width=int(depth_width),
        target_height=int(depth_height),
    )
    center_depth_m, valid_count = sample_depth_median(
        depth_m=depth_m,
        uv=depth_uv,
        window_px=depth_window_px,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
    )
    point_camera = pixel_depth_to_camera_point(
        uv=center_uv,
        depth_m=center_depth_m,
        camera_info=camera_info,
        image_width=int(image_width),
        image_height=int(image_height),
        camera_ray_convention=camera_ray_convention,
    )
    point_world = camera_pose_world.transform_point(point_camera)
    return BboxCenterEstimate(
        bbox_center_uv=(float(center_uv[0]), float(center_uv[1])),
        depth_center_uv=(float(depth_uv[0]), float(depth_uv[1])),
        depth_m=float(center_depth_m),
        depth_valid_count=int(valid_count),
        point_camera_xyz_m=point_camera,
        point_world_xyz_m=point_world,
    )


def estimate_world_xyz(estimate: BboxCenterEstimate | SurfaceSliceEstimate) -> np.ndarray:
    if isinstance(estimate, SurfaceSliceEstimate):
        return estimate.pick_world_xyz_m
    return estimate.point_world_xyz_m


def estimate_camera_xyz(estimate: BboxCenterEstimate | SurfaceSliceEstimate) -> np.ndarray:
    if isinstance(estimate, SurfaceSliceEstimate):
        return estimate.pick_camera_xyz_m
    return estimate.point_camera_xyz_m


def estimate_box_world_from_images(
    image_rgb: np.ndarray,
    depth_m: np.ndarray,
    camera_info: object,
    camera_pose_world: FrameTransform,
    segmenter: SegmentationClient | None = None,
    model_path: str | Path = DEFAULT_YOLOE_26_MODEL,
    classes: Sequence[str] = ("box",),
    device: str | None = None,
    imgsz: int = 1280,
    conf: float = 0.001,
    iou: float = 0.7,
    max_det: int = 10,
    min_select_conf: float = 0.10,
    select_mode: str = "image-center",
    select_index: int | None = None,
    estimate_mode: str = "surface-slice",
    depth_window_px: int = 5,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
    slice_tolerance_m: float = 0.002,
    camera_ray_convention: str = "isaac-y-forward",
    reference_world_xyz_m: Sequence[float] | None = None,
) -> BoxCoordinateResult:
    """Input RGB/depth images and return the selected box world coordinate."""
    image_arr = np.asarray(image_rgb)
    depth_arr = np.asarray(depth_m, dtype=np.float64)
    if image_arr.ndim != 3 or image_arr.shape[2] < 3:
        raise RuntimeError(f"image_rgb must be HxWx3 RGB; got shape={image_arr.shape}")
    if depth_arr.ndim == 3:
        depth_arr = depth_arr[:, :, 0]
    if depth_arr.ndim != 2:
        raise RuntimeError(f"depth_m must be HxW; got shape={depth_arr.shape}")

    image_height, image_width = image_arr.shape[:2]
    detections = detect_boxes(
        image_arr[:, :, :3],
        segmenter=segmenter,
        model_path=model_path,
        classes=classes,
        device=device,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
    )
    selection = choose_box_detection(
        detections=detections,
        image_width=int(image_width),
        image_height=int(image_height),
        depth_m=depth_arr,
        select_mode=select_mode,
        select_index=select_index,
        min_select_conf=min_select_conf,
        depth_window_px=depth_window_px,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
    )

    mode = str(estimate_mode or "surface-slice")
    if mode == "surface-slice":
        if selection.detection.mask is None:
            raise RuntimeError("selected box has no segmentation mask")
        estimate = estimate_surface_slice_world(
            image_rgb=image_arr[:, :, :3],
            depth_m=depth_arr,
            mask=selection.detection.mask,
            camera_info=camera_info,
            camera_pose_world=camera_pose_world,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            slice_tolerance_m=slice_tolerance_m,
            camera_ray_convention=camera_ray_convention,
        )
        size_measurement = measure_surface_slice_size_world(
            image_rgb=image_arr[:, :, :3],
            depth_m=depth_arr,
            mask=selection.detection.mask,
            camera_info=camera_info,
            camera_pose_world=camera_pose_world,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            slice_tolerance_m=slice_tolerance_m,
            camera_ray_convention=camera_ray_convention,
        )
    elif mode == "bbox-center":
        estimate = estimate_bbox_center_world(
            detection=selection.detection,
            depth_m=depth_arr,
            camera_info=camera_info,
            camera_pose_world=camera_pose_world,
            image_width=int(image_width),
            image_height=int(image_height),
            depth_window_px=depth_window_px,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            camera_ray_convention=camera_ray_convention,
        )
        size_measurement = None
    else:
        raise RuntimeError(f"Unsupported estimate_mode={mode!r}")

    predicted_world = estimate_world_xyz(estimate)
    predicted_camera = estimate_camera_xyz(estimate)
    reference = None
    delta = None
    abs_delta = None
    error_norm = None
    calibration = None
    if reference_world_xyz_m is not None:
        reference = np.asarray(reference_world_xyz_m, dtype=np.float64).reshape(3)
        delta = predicted_world - reference
        abs_delta = np.abs(delta)
        error_norm = float(np.linalg.norm(delta))
        calibration = calibrate_camera_translation_from_reference(
            camera_pose_world=camera_pose_world,
            point_camera_xyz_m=predicted_camera,
            reference_world_xyz_m=reference,
        )

    return BoxCoordinateResult(
        detections=list(detections),
        selection=selection,
        estimate_mode=mode,
        estimate=estimate,
        predicted_object_world_xyz_m=predicted_world,
        predicted_object_camera_xyz_m=predicted_camera,
        reference_world_xyz_m=reference,
        delta_xyz_m=delta,
        abs_delta_xyz_m=abs_delta,
        error_norm_m=error_norm,
        camera_world_calibration=calibration,
        surface_slice_size_measurement=size_measurement,
        camera_ray_convention=str(camera_ray_convention),
        depth_window_px=int(depth_window_px),
        min_depth_m=float(min_depth_m),
        max_depth_m=float(max_depth_m),
        slice_tolerance_m=float(slice_tolerance_m),
    )


def depth_image_to_meters(depth_raw: np.ndarray, encoding: str) -> np.ndarray:
    depth = np.asarray(depth_raw)
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    if encoding in ("16UC1", "mono16"):
        return depth.astype(np.float32) / 1000.0
    return depth.astype(np.float32)


def wait_for_current_camera_inputs(
    node,
    frame_client: VisionFrameClient,
    world_frame: str = DEFAULT_WORLD_FRAME,
    camera_frame: str | None = None,
    timeout_sec: float = 10.0,
    warmup_sec: float = 1.0,
    lookup_timeout_sec: float = 0.3,
) -> FrameTransform:
    import rclpy
    from tf2_ros import TransformException

    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    warmup_deadline = min(deadline, time.monotonic() + max(0.0, float(warmup_sec)))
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
                world_frame=world_frame,
                rgb_frame=camera_frame,
                timeout_sec=lookup_timeout_sec,
            )
        except TransformException as exc:
            last_tf_error = str(exc)

    missing = []
    if frame_client.latest_rgb is None:
        missing.append(f"RGB({frame_client.rgb_topic})")
    if frame_client.latest_depth is None:
        missing.append(f"Depth({frame_client.depth_topic})")
    if frame_client.latest_camera_info is None:
        missing.append(f"CameraInfo({frame_client.camera_info_topic})")
    if last_tf_error is not None:
        source_frame = camera_frame or frame_client.get_rgb_frame()
        missing.append(f"TF({world_frame}<-{source_frame}: {last_tf_error})")
    if not missing:
        missing.append("live camera inputs")
    raise RuntimeError("Timed out waiting for " + ", ".join(missing))


def resolve_camera_pose_world(
    tf_camera_pose_world: FrameTransform,
    camera_pose_source: str = "auto",
    camera_pose_json: str | Path | None = None,
    camera_prim_path: str | None = None,
    camera_query: str = "Camera",
    world_frame: str = DEFAULT_WORLD_FRAME,
    camera_frame: str | None = None,
    camera_world_xyz: Sequence[float] | None = None,
    camera_world_quat_xyzw: Sequence[float] | None = None,
) -> tuple[FrameTransform, FrameTransform | None, str]:
    pose = tf_camera_pose_world
    raw_tf = None
    source = "tf"
    requested_source = str(camera_pose_source or "auto").strip().lower()

    if requested_source not in {"auto", "tf", "pose-json", "isaac-stage", "manual"}:
        raise RuntimeError(
            "camera_pose_source must be one of: auto, tf, pose-json, isaac-stage, manual"
        )

    if requested_source == "pose-json" and not camera_pose_json:
        raise RuntimeError("camera_pose_source='pose-json' requires camera_pose_json")
    if (
        requested_source == "manual"
        and camera_world_xyz is None
        and camera_world_quat_xyzw is None
    ):
        raise RuntimeError(
            "camera_pose_source='manual' requires camera_world_xyz or camera_world_quat_xyzw"
        )

    if requested_source == "isaac-stage":
        pose, _prim_path = camera_pose_from_active_stage(
            prim_path=camera_prim_path,
            query=camera_query,
            target_frame=world_frame,
            source_frame=camera_frame,
        )
        raw_tf = tf_camera_pose_world
        source = "isaac_stage"

    elif requested_source == "auto" and not camera_pose_json:
        try:
            pose, _prim_path = camera_pose_from_active_stage(
                prim_path=camera_prim_path,
                query=camera_query,
                target_frame=world_frame,
                source_frame=camera_frame,
            )
            raw_tf = tf_camera_pose_world
            source = "isaac_stage"
        except Exception:
            pose = tf_camera_pose_world
            raw_tf = None
            source = "tf"

    if camera_pose_json:
        pose = load_camera_pose_json(camera_pose_json)
        raw_tf = tf_camera_pose_world
        source = "pose_json"

    if camera_world_xyz is None and camera_world_quat_xyzw is None:
        return pose, raw_tf, source

    translation = (
        tuple(float(value) for value in np.asarray(camera_world_xyz, dtype=np.float64).reshape(3))
        if camera_world_xyz is not None
        else pose.translation_m
    )
    quaternion = (
        tuple(float(value) for value in np.asarray(camera_world_quat_xyzw, dtype=np.float64).reshape(4))
        if camera_world_quat_xyzw is not None
        else pose.quaternion_xyzw
    )
    quat_arr = np.asarray(quaternion, dtype=np.float64).reshape(4)
    quat_norm = float(np.linalg.norm(quat_arr))
    if quat_norm <= 1e-12:
        raise RuntimeError("camera_world_quat_xyzw must not be a zero quaternion")
    quat_arr = quat_arr / quat_norm
    return (
        FrameTransform(
            target_frame=pose.target_frame,
            source_frame=pose.source_frame,
            stamp_sec=pose.stamp_sec,
            translation_m=translation,
            quaternion_xyzw=tuple(float(value) for value in quat_arr),
        ),
        raw_tf or tf_camera_pose_world,
        "manual_override" if source == "tf" else f"{source}+manual_override",
    )


def estimate_box_world_from_current_camera(
    rgb_topic: str = DEFAULT_RGB_TOPIC,
    depth_topic: str = DEFAULT_DEPTH_TOPIC,
    camera_info_topic: str = DEFAULT_CAMERA_INFO_TOPIC,
    world_frame: str = DEFAULT_WORLD_FRAME,
    camera_frame: str | None = None,
    timeout_sec: float = 10.0,
    warmup_sec: float = 1.0,
    lookup_timeout_sec: float = 0.3,
    camera_pose_source: str = "auto",
    camera_pose_json: str | Path | None = None,
    camera_prim_path: str | None = None,
    camera_query: str = "Camera",
    camera_world_xyz: Sequence[float] | None = None,
    camera_world_quat_xyzw: Sequence[float] | None = None,
    **estimate_kwargs,
) -> LiveBoxCoordinateResult:
    """Capture the current ROS RGB-D Camera and return the selected box coordinate."""
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.node import Node

    started_here = False
    if not rclpy.ok():
        rclpy.init()
        started_here = True

    node = Node("box_coordinate_estimator")
    frame_client = VisionFrameClient(
        node,
        camera_info_topic=camera_info_topic,
        rgb_topic=rgb_topic,
        depth_topic=depth_topic,
    )
    bridge = CvBridge()
    try:
        tf_pose = wait_for_current_camera_inputs(
            node=node,
            frame_client=frame_client,
            world_frame=world_frame,
            camera_frame=camera_frame,
            timeout_sec=timeout_sec,
            warmup_sec=warmup_sec,
            lookup_timeout_sec=lookup_timeout_sec,
        )
        camera_pose_world, raw_tf, pose_source = resolve_camera_pose_world(
            tf_pose,
            camera_pose_source=camera_pose_source,
            camera_pose_json=camera_pose_json,
            camera_prim_path=camera_prim_path,
            camera_query=camera_query,
            world_frame=world_frame,
            camera_frame=camera_frame,
            camera_world_xyz=camera_world_xyz,
            camera_world_quat_xyzw=camera_world_quat_xyzw,
        )
        rgb_msg = frame_client.latest_rgb
        depth_msg = frame_client.latest_depth
        camera_info = frame_client.latest_camera_info
        if rgb_msg is None or depth_msg is None or camera_info is None:
            raise RuntimeError("Live RGB/depth/CameraInfo inputs disappeared")

        image_rgb = bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="rgb8")
        depth_raw = bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        depth_m = depth_image_to_meters(depth_raw, depth_msg.encoding)
        result = estimate_box_world_from_images(
            image_rgb=image_rgb,
            depth_m=depth_m,
            camera_info=camera_info,
            camera_pose_world=camera_pose_world,
            **estimate_kwargs,
        )
        return LiveBoxCoordinateResult(
            image_rgb=image_rgb,
            depth_m=depth_m,
            camera_info=camera_info,
            camera_pose_world=camera_pose_world,
            raw_tf_camera_pose_world=raw_tf,
            camera_pose_world_source=pose_source,
            rgb_msg=rgb_msg,
            depth_msg=depth_msg,
            result=result,
        )
    finally:
        node.destroy_node()
        if started_here and rclpy.ok():
            rclpy.shutdown()


def transform_to_dict(transform: FrameTransform | None) -> dict[str, object] | None:
    if transform is None:
        return None
    rotation = transform.rotation_matrix
    return {
        "target_frame": transform.target_frame,
        "source_frame": transform.source_frame,
        "stamp_sec": float(transform.stamp_sec),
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


def bbox_estimate_to_dict(estimate: BboxCenterEstimate) -> dict[str, object]:
    return {
        "bbox_center_uv": list(estimate.bbox_center_uv),
        "depth_center_uv": list(estimate.depth_center_uv),
        "depth_m": float(estimate.depth_m),
        "depth_valid_count": int(estimate.depth_valid_count),
        "point_camera_xyz_m": array_to_list(estimate.point_camera_xyz_m),
        "point_world_xyz_m": array_to_list(estimate.point_world_xyz_m),
    }


def box_coordinate_result_to_dict(result: BoxCoordinateResult) -> dict[str, object]:
    estimate = result.estimate
    surface_estimate = surface_slice_to_dict(estimate) if isinstance(estimate, SurfaceSliceEstimate) else None
    surface_size = (
        surface_slice_size_to_dict(result.surface_slice_size_measurement)
        if result.surface_slice_size_measurement is not None
        else None
    )
    bbox_estimate = bbox_estimate_to_dict(estimate) if isinstance(estimate, BboxCenterEstimate) else None
    calibration = result.camera_world_calibration
    return {
        "status": "ok",
        "detection_count": int(len(result.detections)),
        "qualified_detection_count": int(result.selection.qualified_detection_count),
        "min_select_conf": float(result.selection.min_select_conf),
        "selection_fallback_reason": result.selection.fallback_reason,
        "selected_detection_index": int(result.selection.selected_index),
        "selected_detection": detection_to_dict(result.selection.detection),
        "detections": [detection_to_dict(item) for item in result.detections],
        "estimate_mode": result.estimate_mode,
        "bbox_center_estimate": bbox_estimate,
        "surface_slice_estimate": surface_estimate,
        "surface_slice_size_measurement": surface_size,
        "predicted_object_camera_xyz_m": array_to_list(result.predicted_object_camera_xyz_m),
        "predicted_object_world_xyz_m": array_to_list(result.predicted_object_world_xyz_m),
        "predicted_object_world_xyz_m_calibrated": (
            array_to_list(calibration.calibrated_predicted_world_xyz_m)
            if calibration is not None
            else None
        ),
        "reference_world_xyz_m": array_to_list(result.reference_world_xyz_m),
        "delta_xyz_m": array_to_list(result.delta_xyz_m),
        "abs_delta_xyz_m": array_to_list(result.abs_delta_xyz_m),
        "error_norm_m": result.error_norm_m,
        "error_norm_mm": None if result.error_norm_m is None else float(result.error_norm_m * 1000.0),
        "camera_world_calibration": camera_world_calibration_to_dict(calibration),
        "camera_ray_convention": result.camera_ray_convention,
        "depth_window_px": int(result.depth_window_px),
        "min_depth_m": float(result.min_depth_m),
        "max_depth_m": float(result.max_depth_m),
        "slice_tolerance_m": float(result.slice_tolerance_m),
        "max_world_z_m": (
            float(estimate.max_world_z_m) if isinstance(estimate, SurfaceSliceEstimate) else None
        ),
        "surface_slice_point_count": (
            int(estimate.surface_slice_point_count) if isinstance(estimate, SurfaceSliceEstimate) else None
        ),
        "valid_mask_point_count": (
            int(estimate.valid_mask_point_count) if isinstance(estimate, SurfaceSliceEstimate) else None
        ),
    }


def live_box_coordinate_result_to_dict(live: LiveBoxCoordinateResult) -> dict[str, object]:
    image_height, image_width = live.image_rgb.shape[:2]
    result_dict = box_coordinate_result_to_dict(live.result)
    result_dict.update(
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "image_size_wh": [int(image_width), int(image_height)],
            "depth_size_wh": [int(live.depth_msg.width), int(live.depth_msg.height)],
            "depth_encoding": live.depth_msg.encoding,
            "camera_pose_world_source": live.camera_pose_world_source,
            "camera_pose_world": transform_to_dict(live.camera_pose_world),
            "camera_pose_world_raw_tf": transform_to_dict(live.raw_tf_camera_pose_world),
            "message_frames": {
                "rgb_frame_id": live.rgb_msg.header.frame_id,
                "depth_frame_id": live.depth_msg.header.frame_id,
                "camera_info_frame_id": live.camera_info.header.frame_id,
            },
            "camera_info": {
                "width": int(live.camera_info.width),
                "height": int(live.camera_info.height),
                "k": [float(value) for value in live.camera_info.k],
                "d": [float(value) for value in live.camera_info.d],
                "r": [float(value) for value in live.camera_info.r],
                "p": [float(value) for value in live.camera_info.p],
                "distortion_model": live.camera_info.distortion_model,
            },
        }
    )
    return result_dict


def save_debug_overlay(
    image_rgb: np.ndarray,
    detections: Sequence[SegmentationDetection],
    result: BoxCoordinateResult | None,
    output: str | Path,
    overlay_mode: str = "all",
) -> Path:
    output_path = Path(output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = np.asarray(image_rgb).copy()[:, :, :3]
    overlay = canvas.copy()
    mode = str(overlay_mode or "all").strip().lower()
    selected_detection = result.selection.detection if result is not None else None
    if mode == "all":
        overlay_detections = list(detections)
    elif mode == "selected":
        overlay_detections = [selected_detection] if selected_detection is not None else []
    elif mode in {"highest-confidence", "highest_confidence", "max-confidence", "max_confidence"}:
        overlay_detections = (
            [max(detections, key=lambda item: float(item.confidence))]
            if detections
            else []
        )
    else:
        raise ValueError(
            "overlay_mode must be one of: all, selected, highest-confidence"
        )

    for detection in overlay_detections:
        if detection.mask is None:
            continue
        mask = np.asarray(detection.mask) > 0
        overlay[mask] = np.array((255, 90, 90), dtype=np.uint8)
    canvas = cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0.0)

    for detection in overlay_detections:
        selected = detection is selected_detection
        color = (255, 80, 80) if selected else (160, 160, 160)
        thickness = 2 if selected else 1
        x1, y1, x2, y2 = [int(round(value)) for value in detection.bbox_xyxy]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        mask_u, mask_v = [int(round(value)) for value in detection.mask_center_uv]
        cv2.drawMarker(canvas, (mask_u, mask_v), (80, 160, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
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

    if result is not None and selected_detection in overlay_detections:
        if isinstance(result.estimate, SurfaceSliceEstimate):
            marker_uv = result.estimate.pick_image_uv
        else:
            marker_uv = result.estimate.bbox_center_uv
        u, v = [int(round(value)) for value in marker_uv]
        cv2.drawMarker(canvas, (u, v), (80, 240, 120), cv2.MARKER_CROSS, 24, 2)

    cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return output_path


def write_result_json(payload: dict[str, object], output: str | Path) -> Path:
    output_path = Path(output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def _safe_filename_part(value: object, fallback: str = "value") -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._-")
    return text or fallback


def _output_path(output_dir: Path, requested: str | None, default_name: str) -> Path:
    if requested:
        requested_path = Path(requested).expanduser()
        if requested_path.is_absolute():
            return requested_path
        return output_dir / requested_path.name
    return output_dir / default_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Current Camera RGB-D input -> box segmentation -> selected box world coordinate."
    )
    parser.add_argument("--rgb-topic", default=DEFAULT_RGB_TOPIC)
    parser.add_argument("--depth-topic", default=DEFAULT_DEPTH_TOPIC)
    parser.add_argument("--camera-info-topic", default=DEFAULT_CAMERA_INFO_TOPIC)
    parser.add_argument("--world-frame", default=DEFAULT_WORLD_FRAME)
    parser.add_argument("--camera-frame", default=None)
    parser.add_argument(
        "--camera-pose-source",
        choices=("auto", "tf", "isaac-stage", "pose-json", "manual"),
        default="auto",
        help=(
            "auto tries the active Isaac stage first when available, then TF. "
            "Use isaac-stage inside Isaac Python to force the current Camera prim pose."
        ),
    )
    parser.add_argument("--camera-pose-json", default=None)
    parser.add_argument("--camera-prim-path", default=os.environ.get("VISION_CAMERA_PRIM_PATH"))
    parser.add_argument("--camera-query", default=os.environ.get("VISION_CAMERA_QUERY", "Camera"))
    parser.add_argument("--camera-world-xyz", nargs=3, type=float, default=None)
    parser.add_argument("--camera-world-quat-xyzw", nargs=4, type=float, default=None)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--lookup-timeout", type=float, default=0.3)
    parser.add_argument("--warmup-sec", type=float, default=1.0)
    parser.add_argument("--model", default=str(DEFAULT_YOLOE_26_MODEL))
    parser.add_argument("--classes", nargs="+", default=["box"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=10)
    parser.add_argument("--min-select-conf", type=float, default=0.10)
    parser.add_argument(
        "--select-mode",
        choices=("confidence", "image-center", "depth-nearest"),
        default="image-center",
    )
    parser.add_argument("--select-index", type=int, default=None)
    parser.add_argument(
        "--estimate-mode",
        choices=("surface-slice", "bbox-center"),
        default="surface-slice",
    )
    parser.add_argument(
        "--camera-ray-convention",
        choices=("isaac-y-forward", "isaac-usd", "ros-optical"),
        default="isaac-y-forward",
    )
    parser.add_argument("--depth-window-px", type=int, default=5)
    parser.add_argument("--min-depth-m", type=float, default=0.05)
    parser.add_argument("--max-depth-m", type=float, default=10.0)
    parser.add_argument("--slice-tolerance-m", type=float, default=0.002)
    parser.add_argument("--actual-world", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--save-json", default=None)
    parser.add_argument("--save-overlay", default=None)
    parser.add_argument(
        "--debug-report",
        action="store_true",
        help=(
            "Print and save a detailed data-log report: detection center, "
            "camera-local point, camera-to-world matrix, world point, "
            "and surface-slice highest-z/xy selection details."
        ),
    )
    return parser.parse_args()


def print_summary(live: LiveBoxCoordinateResult, overlay_path: Path, json_path: Path) -> None:
    result = live.result
    selected = result.selection.detection
    xyz, rpy = live.camera_pose_world.xyz_rpy_deg()
    print("========== box_coordinate_estimator ==========")
    print(f"camera pose source        : {live.camera_pose_world_source}")
    print(f"camera world xyz [m]      : {format_vec(xyz)}")
    print(f"camera rpy [deg]          : {format_vec(rpy)}")
    print(f"detection count           : {len(result.detections)}")
    print(f"qualified detections      : {result.selection.qualified_detection_count}")
    print(f"min select conf           : {result.selection.min_select_conf:.3f}")
    if result.selection.fallback_reason:
        print(f"selection fallback        : {result.selection.fallback_reason}")
    print(f"selected detection index  : {result.selection.selected_index}")
    print(f"selected label/conf       : {selected.label} / {selected.confidence:.4f}")
    print(f"estimate mode             : {result.estimate_mode}")
    print(f"object camera xyz [m]     : {format_vec(result.predicted_object_camera_xyz_m)}")
    print(f"object world xyz [m]      : {format_vec(result.predicted_object_world_xyz_m)}")
    if result.reference_world_xyz_m is not None:
        print(f"actual world xyz [m]      : {format_vec(result.reference_world_xyz_m)}")
        print(f"delta xyz [m]             : {format_vec(result.delta_xyz_m)}")
        print(f"error norm [m]            : {result.error_norm_m:.9f}")
        print(f"error norm [mm]           : {result.error_norm_m * 1000.0:.6f}")
    print(f"overlay saved             : {overlay_path}")
    print(f"result json saved         : {json_path}")
    print("==============================================")


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    class_name = _safe_filename_part("_".join(args.classes), "box")
    stem = f"box_coordinate_estimator_{timestamp}_{class_name}_{args.estimate_mode}"
    json_path = _output_path(output_dir, args.save_json, f"{stem}_result.json")
    overlay_path = _output_path(output_dir, args.save_overlay, f"{stem}_overlay.png")

    try:
        live = estimate_box_world_from_current_camera(
            rgb_topic=args.rgb_topic,
            depth_topic=args.depth_topic,
            camera_info_topic=args.camera_info_topic,
            world_frame=args.world_frame,
            camera_frame=args.camera_frame,
            timeout_sec=args.timeout,
            warmup_sec=args.warmup_sec,
            lookup_timeout_sec=args.lookup_timeout,
            camera_pose_source=args.camera_pose_source,
            camera_pose_json=args.camera_pose_json,
            camera_prim_path=args.camera_prim_path,
            camera_query=args.camera_query,
            camera_world_xyz=args.camera_world_xyz,
            camera_world_quat_xyzw=args.camera_world_quat_xyzw,
            model_path=args.model,
            classes=args.classes,
            device=args.device,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            min_select_conf=args.min_select_conf,
            select_mode=args.select_mode,
            select_index=args.select_index,
            estimate_mode=args.estimate_mode,
            depth_window_px=args.depth_window_px,
            min_depth_m=args.min_depth_m,
            max_depth_m=args.max_depth_m,
            slice_tolerance_m=args.slice_tolerance_m,
            camera_ray_convention=args.camera_ray_convention,
            reference_world_xyz_m=args.actual_world,
        )
    except Exception as exc:
        print(f"[BOX COORDINATE ERROR] {exc}", file=sys.stderr)
        return 1

    saved_overlay = save_debug_overlay(live.image_rgb, live.result.detections, live.result, overlay_path)
    payload = live_box_coordinate_result_to_dict(live)
    payload.update(
        {
            "rgb_topic": args.rgb_topic,
            "depth_topic": args.depth_topic,
            "camera_info_topic": args.camera_info_topic,
            "world_frame": args.world_frame,
            "camera_frame_arg": args.camera_frame,
            "camera_pose_source_arg": args.camera_pose_source,
            "camera_pose_json": args.camera_pose_json,
            "camera_prim_path": args.camera_prim_path,
            "camera_query": args.camera_query,
            "camera_ray_convention": args.camera_ray_convention,
            "model": str(resolve_model_path(args.model)),
            "classes": list(args.classes),
            "imgsz": int(args.imgsz),
            "conf": float(args.conf),
            "iou": float(args.iou),
            "max_det": int(args.max_det),
            "select_mode": args.select_mode,
            "select_index": args.select_index,
            "depth_window_px": int(args.depth_window_px),
            "min_depth_m": float(args.min_depth_m),
            "max_depth_m": float(args.max_depth_m),
            "slice_tolerance_m": float(args.slice_tolerance_m),
            "actual_world": args.actual_world,
            "overlay_path": str(saved_overlay),
            "debug_report_enabled": bool(args.debug_report),
        }
    )
    if args.debug_report:
        try:
            from .box_debug_report import box_debug_report_to_dict, print_box_debug_report
        except ImportError:
            from vision.box_debug_report import box_debug_report_to_dict, print_box_debug_report

        payload["debug_report"] = box_debug_report_to_dict(live)
    saved_json = write_result_json(payload, json_path)
    print_summary(live, saved_overlay, saved_json)
    if args.debug_report:
        print_box_debug_report(live)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
