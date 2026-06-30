#!/usr/bin/env python3
"""Synthetic tests for box coordinate estimator module boundaries."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import sys

import cv2
import numpy as np

try:
    from .box_coordinate_estimator import (
        LiveBoxCoordinateResult,
        choose_box_detection,
        estimate_box_world_from_images,
        resolve_camera_pose_world,
        save_debug_overlay,
    )
    from .box_debug_report import box_debug_report_to_dict, format_box_debug_report
    from .frames import FrameTransform
    from .vlm import SegmentationDetection
except ImportError:
    package_root = Path(__file__).resolve().parents[1]
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from vision.box_coordinate_estimator import (
        LiveBoxCoordinateResult,
        choose_box_detection,
        estimate_box_world_from_images,
        resolve_camera_pose_world,
        save_debug_overlay,
    )
    from vision.box_debug_report import box_debug_report_to_dict, format_box_debug_report
    from vision.frames import FrameTransform
    from vision.vlm import SegmentationDetection


class FakeSegmenter:
    def __init__(self, detections: list[SegmentationDetection]) -> None:
        self.detections = detections

    def detect(self, image_rgb: np.ndarray) -> list[SegmentationDetection]:
        return list(self.detections)


def make_camera_info(width: int, height: int):
    return SimpleNamespace(
        header=SimpleNamespace(frame_id="Camera"),
        width=width,
        height=height,
        k=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        d=[],
        r=[],
        p=[],
        distortion_model="plumb_bob",
    )


def make_pose() -> FrameTransform:
    return FrameTransform(
        target_frame="world",
        source_frame="Camera",
        stamp_sec=0.0,
        translation_m=(0.0, 0.0, 0.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
    )


def make_detection(confidence: float, center_uv: tuple[float, float]) -> SegmentationDetection:
    u, v = center_uv
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[int(round(v)), int(round(u))] = 1
    return SegmentationDetection(
        label="box",
        confidence=float(confidence),
        class_id=0,
        bbox_xyxy=(u - 0.5, v - 0.5, u + 0.5, v + 0.5),
        mask_center_uv=(float(u), float(v)),
        mask_area_px=1,
        mask=mask,
    )


def test_image_center_selection_and_surface_slice_coordinate() -> None:
    image_rgb = np.zeros((5, 5, 3), dtype=np.uint8)
    depth_m = np.full((5, 5), 1.0, dtype=np.float32)
    detections = [
        make_detection(0.30, (4.0, 4.0)),
        make_detection(0.12, (2.0, 2.0)),
    ]
    result = estimate_box_world_from_images(
        image_rgb=image_rgb,
        depth_m=depth_m,
        camera_info=make_camera_info(5, 5),
        camera_pose_world=make_pose(),
        segmenter=FakeSegmenter(detections),
        min_select_conf=0.10,
        select_mode="image-center",
        estimate_mode="surface-slice",
        camera_ray_convention="ros-optical",
    )

    if result.selection.selected_index != 1:
        raise AssertionError(f"selected_index={result.selection.selected_index}")
    expected = np.array([2.0, 2.0, 1.0], dtype=np.float64)
    if not np.allclose(result.predicted_object_world_xyz_m, expected, atol=1e-6):
        raise AssertionError(
            f"world={result.predicted_object_world_xyz_m} expected={expected}"
        )
    if result.surface_slice_size_measurement is None:
        raise AssertionError("surface_slice_size_measurement is missing")


def test_select_fallback_highest_confidence_when_threshold_has_no_candidate() -> None:
    detections = [
        make_detection(0.03, (2.0, 2.0)),
        make_detection(0.08, (4.0, 4.0)),
    ]
    selection = choose_box_detection(
        detections=detections,
        image_width=5,
        image_height=5,
        min_select_conf=0.10,
        select_mode="image-center",
    )
    if selection.selected_index != 1:
        raise AssertionError(f"selected_index={selection.selected_index}")
    if not selection.fallback_reason:
        raise AssertionError("fallback_reason is missing")


def test_camera_pose_auto_falls_back_to_tf_without_isaac_context() -> None:
    tf_pose = FrameTransform(
        target_frame="world",
        source_frame="Camera",
        stamp_sec=1.0,
        translation_m=(1.0, 2.0, 3.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
    )
    pose, raw_tf, source = resolve_camera_pose_world(
        tf_pose,
        camera_pose_source="auto",
    )
    if pose != tf_pose:
        raise AssertionError("auto pose did not fall back to TF")
    if raw_tf is not None:
        raise AssertionError("raw_tf should be None for plain TF fallback")
    if source != "tf":
        raise AssertionError(f"source={source!r}")


def test_manual_pose_source_requires_override() -> None:
    try:
        resolve_camera_pose_world(make_pose(), camera_pose_source="manual")
    except RuntimeError as exc:
        if "requires" not in str(exc):
            raise
        return
    raise AssertionError("manual camera pose source accepted no override")


def test_debug_report_includes_detection_center_and_surface_slice_details() -> None:
    image_rgb = np.zeros((5, 5, 3), dtype=np.uint8)
    depth_m = np.full((5, 5), 1.0, dtype=np.float32)
    detection = make_detection(0.30, (2.0, 2.0))
    result = estimate_box_world_from_images(
        image_rgb=image_rgb,
        depth_m=depth_m,
        camera_info=make_camera_info(5, 5),
        camera_pose_world=make_pose(),
        segmenter=FakeSegmenter([detection]),
        min_select_conf=0.10,
        select_mode="image-center",
        estimate_mode="surface-slice",
        camera_ray_convention="ros-optical",
        reference_world_xyz_m=(2.0, 2.0, 1.0),
    )
    image_msg = SimpleNamespace(
        header=SimpleNamespace(frame_id="Camera"),
        width=5,
        height=5,
        encoding="rgb8",
    )
    depth_msg = SimpleNamespace(
        header=SimpleNamespace(frame_id="Camera"),
        width=5,
        height=5,
        encoding="32FC1",
    )
    live = LiveBoxCoordinateResult(
        image_rgb=image_rgb,
        depth_m=depth_m,
        camera_info=make_camera_info(5, 5),
        camera_pose_world=make_pose(),
        raw_tf_camera_pose_world=None,
        camera_pose_world_source="test",
        rgb_msg=image_msg,
        depth_msg=depth_msg,
        result=result,
    )
    report = box_debug_report_to_dict(live)
    surface = report["segmentation_surface_slice"]
    if surface is None:
        raise AssertionError("segmentation_surface_slice is missing")
    if surface["highest_z_point"]["pixel_uv"] is None:
        raise AssertionError("highest z pixel was not reported")
    if report["bbox_center_point"]["local_camera_xyz_m"] is None:
        raise AssertionError("bbox center local camera point was not reported")
    formatted = format_box_debug_report(live)
    for required_text in (
        "BOX VISION DEBUG REPORT",
        "highest_z_pixel_uv",
        "matrix_4x4",
        "error_xy_m",
    ):
        if required_text not in formatted:
            raise AssertionError(f"debug report missing {required_text!r}")


def test_save_overlay_highest_confidence_draws_only_highest_detection() -> None:
    image_rgb = np.zeros((40, 40, 3), dtype=np.uint8)

    def detection_with_mask(confidence: float, center_uv: tuple[float, float]) -> SegmentationDetection:
        u, v = center_uv
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[int(round(v)), int(round(u))] = 1
        return SegmentationDetection(
            label="box",
            confidence=float(confidence),
            class_id=0,
            bbox_xyxy=(u - 1.0, v - 1.0, u + 1.0, v + 1.0),
            mask_center_uv=(float(u), float(v)),
            mask_area_px=1,
            mask=mask,
        )

    low = detection_with_mask(0.10, (2.0, 30.0))
    high = detection_with_mask(0.90, (30.0, 10.0))
    with tempfile.TemporaryDirectory() as temp_dir:
        output = Path(temp_dir) / "highest_overlay.png"
        save_debug_overlay(
            image_rgb=image_rgb,
            detections=[low, high],
            result=None,
            output=output,
            overlay_mode="highest-confidence",
        )
        saved_bgr = cv2.imread(str(output), cv2.IMREAD_COLOR)
        if saved_bgr is None:
            raise AssertionError("saved overlay image could not be read")
        saved_rgb = cv2.cvtColor(saved_bgr, cv2.COLOR_BGR2RGB)
        if np.any(saved_rgb[30, 2] != 0):
            raise AssertionError("low-confidence detection was drawn")
        if not np.any(saved_rgb[10, 30] != 0):
            raise AssertionError("highest-confidence detection was not drawn")


def main() -> int:
    test_image_center_selection_and_surface_slice_coordinate()
    test_select_fallback_highest_confidence_when_threshold_has_no_candidate()
    test_camera_pose_auto_falls_back_to_tf_without_isaac_context()
    test_manual_pose_source_requires_override()
    test_debug_report_includes_detection_center_and_surface_slice_details()
    test_save_overlay_highest_confidence_draws_only_highest_detection()
    print("box_coordinate_estimator_synthetic_ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
