#!/usr/bin/env python3
"""Synthetic check for surface-slice RGB-D world coordinate estimation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

try:
    from .frames import FrameTransform
    from .surface_slice_pick import estimate_surface_slice_world
    from .surface_slice_size import measure_surface_slice_size_world
except ImportError:
    package_root = Path(__file__).resolve().parents[1]
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from vision.frames import FrameTransform
    from vision.surface_slice_pick import estimate_surface_slice_world
    from vision.surface_slice_size import measure_surface_slice_size_world


def make_camera_info(width: int, height: int):
    return SimpleNamespace(
        width=width,
        height=height,
        k=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    )


def test_surface_slice_world_mean_xy_max_z() -> None:
    image_rgb = np.zeros((5, 5, 3), dtype=np.uint8)
    depth_m = np.full((5, 5), 1.0, dtype=np.float32)
    mask = np.zeros((5, 5), dtype=np.uint8)

    samples = {
        (1, 1): 1.004,
        (3, 1): 1.004,
        (1, 3): 1.003,
        (3, 3): 1.001,
        (2, 2): 0.500,
    }
    for (u, v), depth in samples.items():
        mask[v, u] = 1
        depth_m[v, u] = depth

    camera_pose_world = FrameTransform(
        target_frame="world",
        source_frame="Camera",
        stamp_sec=0.0,
        translation_m=(0.0, 0.0, 0.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
    )
    estimate = estimate_surface_slice_world(
        image_rgb=image_rgb,
        depth_m=depth_m,
        mask=mask,
        camera_info=make_camera_info(width=5, height=5),
        camera_pose_world=camera_pose_world,
        min_depth_m=0.05,
        max_depth_m=10.0,
        slice_tolerance_m=0.002,
        camera_ray_convention="ros-optical",
    )

    expected_world = np.array(
        [
            (1.0 * 1.004 + 3.0 * 1.004 + 1.0 * 1.003) / 3.0,
            (1.0 * 1.004 + 1.0 * 1.004 + 3.0 * 1.003) / 3.0,
            1.004,
        ],
        dtype=np.float64,
    )
    if not np.allclose(estimate.pick_world_xyz_m, expected_world, atol=1e-6):
        raise AssertionError(
            f"pick_world_xyz_m={estimate.pick_world_xyz_m} expected={expected_world}"
        )
    if estimate.surface_slice_point_count != 3:
        raise AssertionError(f"surface_slice_point_count={estimate.surface_slice_point_count}")
    if estimate.valid_mask_point_count != 5:
        raise AssertionError(f"valid_mask_point_count={estimate.valid_mask_point_count}")


def test_surface_slice_size_measurement() -> None:
    image_rgb = np.zeros((7, 7, 3), dtype=np.uint8)
    depth_m = np.full((7, 7), 1.0, dtype=np.float32)
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[2:5, 1:5] = 1
    camera_pose_world = FrameTransform(
        target_frame="world",
        source_frame="Camera",
        stamp_sec=0.0,
        translation_m=(0.0, 0.0, 0.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
    )
    measurement = measure_surface_slice_size_world(
        image_rgb=image_rgb,
        depth_m=depth_m,
        mask=mask,
        camera_info=make_camera_info(width=7, height=7),
        camera_pose_world=camera_pose_world,
        min_depth_m=0.05,
        max_depth_m=10.0,
        slice_tolerance_m=0.002,
        camera_ray_convention="ros-optical",
    )
    expected_axis_size = np.array([3.0, 2.0], dtype=np.float64)
    if not np.allclose(measurement.axis_aligned_size_xy_m, expected_axis_size, atol=1e-6):
        raise AssertionError(
            "axis_aligned_size_xy_m="
            f"{measurement.axis_aligned_size_xy_m} expected={expected_axis_size}"
        )
    expected_pca_size = np.array([3.0, 2.0], dtype=np.float64)
    if not np.allclose(measurement.pca_size_xy_m, expected_pca_size, atol=1e-6):
        raise AssertionError(
            f"pca_size_xy_m={measurement.pca_size_xy_m} expected={expected_pca_size}"
        )
    if measurement.surface_slice_point_count != 12:
        raise AssertionError(
            f"surface_slice_point_count={measurement.surface_slice_point_count}"
        )


def main() -> int:
    test_surface_slice_world_mean_xy_max_z()
    test_surface_slice_size_measurement()
    print("surface_slice_synthetic_ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
