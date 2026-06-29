#!/usr/bin/env python3
"""Synthetic check for camera-to-world single-point translation calibration."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

try:
    from .camera_world_calibration import calibrate_camera_translation_from_reference
    from .frames import FrameTransform
except ImportError:
    package_root = Path(__file__).resolve().parents[1]
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from vision.camera_world_calibration import calibrate_camera_translation_from_reference
    from vision.frames import FrameTransform


def test_single_point_translation_calibration() -> None:
    camera_pose = FrameTransform(
        target_frame="world",
        source_frame="Camera",
        stamp_sec=0.0,
        translation_m=(0.1, -0.2, 0.3),
        quaternion_xyzw=(0.0, 0.0, 1.0, 0.0),
    )
    point_camera = np.array([0.25, -0.5, 1.5], dtype=np.float64)
    reference_world = np.array([1.4, 2.2, 0.7], dtype=np.float64)

    calibration = calibrate_camera_translation_from_reference(
        camera_pose_world=camera_pose,
        point_camera_xyz_m=point_camera,
        reference_world_xyz_m=reference_world,
    )

    if not np.allclose(calibration.calibrated_predicted_world_xyz_m, reference_world):
        raise AssertionError(
            "calibrated point does not match reference: "
            f"{calibration.calibrated_predicted_world_xyz_m} vs {reference_world}"
        )
    expected_translation = reference_world - camera_pose.rotation_matrix @ point_camera
    actual_translation = np.asarray(
        calibration.calibrated_camera_pose_world.translation_m,
        dtype=np.float64,
    )
    if not np.allclose(actual_translation, expected_translation):
        raise AssertionError(f"translation={actual_translation} expected={expected_translation}")
    if calibration.residual_norm_m > 1e-9:
        raise AssertionError(f"residual_norm_m={calibration.residual_norm_m}")


def main() -> int:
    test_single_point_translation_calibration()
    print("camera_world_calibration_synthetic_ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
