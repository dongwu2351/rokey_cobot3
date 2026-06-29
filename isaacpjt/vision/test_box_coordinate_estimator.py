#!/usr/bin/env python3
"""Synthetic tests for box coordinate estimator module boundaries."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

try:
    from .box_coordinate_estimator import (
        choose_box_detection,
        estimate_box_world_from_images,
    )
    from .frames import FrameTransform
    from .vlm import SegmentationDetection
except ImportError:
    package_root = Path(__file__).resolve().parents[1]
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from vision.box_coordinate_estimator import (
        choose_box_detection,
        estimate_box_world_from_images,
    )
    from vision.frames import FrameTransform
    from vision.vlm import SegmentationDetection


class FakeSegmenter:
    def __init__(self, detections: list[SegmentationDetection]) -> None:
        self.detections = detections

    def detect(self, image_rgb: np.ndarray) -> list[SegmentationDetection]:
        return list(self.detections)


def make_camera_info(width: int, height: int):
    return SimpleNamespace(
        width=width,
        height=height,
        k=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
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


def main() -> int:
    test_image_center_selection_and_surface_slice_coordinate()
    test_select_fallback_highest_confidence_when_threshold_has_no_candidate()
    print("box_coordinate_estimator_synthetic_ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
