"""Camera-to-world calibration helpers for RGB-D pick points."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Sequence

import numpy as np

try:
    from .frames import FrameTransform
except ImportError:
    package_root = Path(__file__).resolve().parents[1]
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from vision.frames import FrameTransform


@dataclass(frozen=True)
class CameraWorldCalibration:
    """Single-point camera translation calibration.

    One camera/world correspondence can solve only translation when the camera
    rotation is already known. Use multiple non-collinear correspondences if the
    rotation also needs to be estimated.
    """

    method: str
    point_camera_xyz_m: np.ndarray
    reference_world_xyz_m: np.ndarray
    raw_predicted_world_xyz_m: np.ndarray
    calibrated_predicted_world_xyz_m: np.ndarray
    raw_camera_pose_world: FrameTransform
    calibrated_camera_pose_world: FrameTransform
    translation_delta_m: np.ndarray
    residual_xyz_m: np.ndarray
    residual_norm_m: float


def calibrate_camera_translation_from_reference(
    camera_pose_world: FrameTransform,
    point_camera_xyz_m: Sequence[float],
    reference_world_xyz_m: Sequence[float],
) -> CameraWorldCalibration:
    """Return a camera pose whose translation maps one camera point to reference.

    The existing rotation/quaternion is preserved:
        world_point = R_world_camera @ camera_point + t_world_camera
        t_calibrated = reference_world_point - R_world_camera @ camera_point
    """

    camera_point = np.asarray(point_camera_xyz_m, dtype=np.float64).reshape(3)
    reference_world = np.asarray(reference_world_xyz_m, dtype=np.float64).reshape(3)
    rotation = camera_pose_world.rotation_matrix

    raw_world = camera_pose_world.transform_point(camera_point)
    calibrated_translation = reference_world - rotation @ camera_point
    raw_translation = np.asarray(camera_pose_world.translation_m, dtype=np.float64).reshape(3)

    calibrated_pose = FrameTransform(
        target_frame=camera_pose_world.target_frame,
        source_frame=camera_pose_world.source_frame,
        stamp_sec=camera_pose_world.stamp_sec,
        translation_m=tuple(float(value) for value in calibrated_translation),
        quaternion_xyzw=tuple(float(value) for value in camera_pose_world.quaternion_xyzw),
    )
    calibrated_world = calibrated_pose.transform_point(camera_point)
    residual = calibrated_world - reference_world

    return CameraWorldCalibration(
        method="single-point-translation-preserve-rotation",
        point_camera_xyz_m=camera_point,
        reference_world_xyz_m=reference_world,
        raw_predicted_world_xyz_m=raw_world,
        calibrated_predicted_world_xyz_m=calibrated_world,
        raw_camera_pose_world=camera_pose_world,
        calibrated_camera_pose_world=calibrated_pose,
        translation_delta_m=calibrated_translation - raw_translation,
        residual_xyz_m=residual,
        residual_norm_m=float(np.linalg.norm(residual)),
    )


def camera_point_to_world(
    camera_pose_world: FrameTransform,
    point_camera_xyz_m: Sequence[float],
) -> np.ndarray:
    """Transform a camera-local point into world coordinates."""

    return camera_pose_world.transform_point(point_camera_xyz_m)


def array_to_list(values: Sequence[float] | np.ndarray | None) -> list[float] | None:
    if values is None:
        return None
    return [float(value) for value in np.asarray(values, dtype=np.float64).reshape(-1)]


def transform_to_dict(transform: FrameTransform) -> dict[str, object]:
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


def camera_world_calibration_to_dict(
    calibration: CameraWorldCalibration | None,
) -> dict[str, object] | None:
    if calibration is None:
        return None
    return {
        "method": calibration.method,
        "assumption": "camera rotation is trusted; only translation is solved from one reference point",
        "point_camera_xyz_m": array_to_list(calibration.point_camera_xyz_m),
        "reference_world_xyz_m": array_to_list(calibration.reference_world_xyz_m),
        "raw_predicted_world_xyz_m": array_to_list(calibration.raw_predicted_world_xyz_m),
        "calibrated_predicted_world_xyz_m": array_to_list(
            calibration.calibrated_predicted_world_xyz_m
        ),
        "raw_camera_pose_world": transform_to_dict(calibration.raw_camera_pose_world),
        "calibrated_camera_pose_world": transform_to_dict(
            calibration.calibrated_camera_pose_world
        ),
        "translation_delta_m": array_to_list(calibration.translation_delta_m),
        "residual_xyz_m": array_to_list(calibration.residual_xyz_m),
        "residual_norm_m": float(calibration.residual_norm_m),
    }


def _array_from_payload(values: object, *, name: str) -> np.ndarray:
    if values is None:
        raise RuntimeError(f"{name} is missing")
    return np.asarray(values, dtype=np.float64).reshape(3)


def camera_pose_from_result_payload(
    payload: dict[str, object],
    pose_key: str = "camera_pose_world",
) -> FrameTransform:
    pose = payload.get(pose_key)
    if not isinstance(pose, dict):
        raise RuntimeError(f"result JSON has no {pose_key} object")
    return FrameTransform(
        target_frame=str(pose.get("target_frame") or payload.get("world_frame") or "world"),
        source_frame=str(pose.get("source_frame") or payload.get("camera_frame_arg") or "Camera"),
        stamp_sec=float(pose.get("stamp_sec") or 0.0),
        translation_m=tuple(
            float(value) for value in _array_from_payload(pose.get("xyz_m"), name="camera_pose_world.xyz_m")
        ),
        quaternion_xyzw=tuple(
            float(value)
            for value in np.asarray(pose.get("quaternion_xyzw"), dtype=np.float64).reshape(4)
        ),
    )


def camera_point_from_result_payload(
    payload: dict[str, object],
) -> tuple[np.ndarray, str]:
    selected = payload.get("selected_result")
    if not isinstance(selected, dict):
        raise RuntimeError("result JSON has no selected_result object")

    surface = selected.get("surface_slice_estimate")
    if isinstance(surface, dict) and surface.get("pick_camera_xyz_m") is not None:
        return (
            _array_from_payload(
                surface.get("pick_camera_xyz_m"),
                name="selected_result.surface_slice_estimate.pick_camera_xyz_m",
            ),
            "selected_result.surface_slice_estimate.pick_camera_xyz_m",
        )

    bbox = selected.get("bbox_center_estimate")
    if isinstance(bbox, dict) and bbox.get("point_camera_xyz_m") is not None:
        return (
            _array_from_payload(
                bbox.get("point_camera_xyz_m"),
                name="selected_result.bbox_center_estimate.point_camera_xyz_m",
            ),
            "selected_result.bbox_center_estimate.point_camera_xyz_m",
        )

    raise RuntimeError("result JSON has no camera-space pick point")


def apply_camera_pose_override(
    camera_pose_world: FrameTransform,
    camera_world_xyz: Sequence[float] | None = None,
    camera_world_quat_xyzw: Sequence[float] | None = None,
) -> tuple[FrameTransform, bool]:
    if camera_world_xyz is None and camera_world_quat_xyzw is None:
        return camera_pose_world, False

    translation = (
        tuple(float(value) for value in np.asarray(camera_world_xyz, dtype=np.float64).reshape(3))
        if camera_world_xyz is not None
        else camera_pose_world.translation_m
    )
    quaternion = (
        tuple(float(value) for value in np.asarray(camera_world_quat_xyzw, dtype=np.float64).reshape(4))
        if camera_world_quat_xyzw is not None
        else camera_pose_world.quaternion_xyzw
    )
    quat_arr = np.asarray(quaternion, dtype=np.float64).reshape(4)
    quat_norm = float(np.linalg.norm(quat_arr))
    if quat_norm <= 1e-12:
        raise RuntimeError("--camera-world-quat-xyzw must not be a zero quaternion")
    quat_arr = quat_arr / quat_norm

    return (
        FrameTransform(
            target_frame=camera_pose_world.target_frame,
            source_frame=camera_pose_world.source_frame,
            stamp_sec=camera_pose_world.stamp_sec,
            translation_m=translation,
            quaternion_xyzw=tuple(float(value) for value in quat_arr),
        ),
        True,
    )


def _format_vec(values: Sequence[float] | np.ndarray) -> str:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return "[" + ", ".join(f"{float(value):.6f}" for value in arr) + "]"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Transform a box camera-local point into world coordinates, optionally "
            "calibrating camera translation from one known world coordinate."
        )
    )
    parser.add_argument("--vision-result-json", required=True)
    parser.add_argument("--reference-world", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--point-camera", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--camera-world-xyz", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--camera-world-quat-xyzw",
        nargs=4,
        type=float,
        default=None,
        metavar=("QX", "QY", "QZ", "QW"),
    )
    parser.add_argument(
        "--use-calibrated-camera-pose",
        action="store_true",
        help="Use camera_pose_world_calibrated_from_reference from the result JSON when present.",
    )
    parser.add_argument("--output-json", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result_path = Path(args.vision_result_json).expanduser()
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    pose_key = (
        "camera_pose_world_calibrated_from_reference"
        if args.use_calibrated_camera_pose
        else "camera_pose_world"
    )
    camera_pose = camera_pose_from_result_payload(payload, pose_key=pose_key)
    camera_pose, pose_overridden = apply_camera_pose_override(
        camera_pose,
        camera_world_xyz=args.camera_world_xyz,
        camera_world_quat_xyzw=args.camera_world_quat_xyzw,
    )
    if args.point_camera is None:
        point_camera, point_source = camera_point_from_result_payload(payload)
    else:
        point_camera = np.asarray(args.point_camera, dtype=np.float64).reshape(3)
        point_source = "--point-camera"

    box_world = camera_point_to_world(camera_pose, point_camera)
    calibration = None
    if args.reference_world is not None:
        calibration = calibrate_camera_translation_from_reference(
            camera_pose_world=camera_pose,
            point_camera_xyz_m=point_camera,
            reference_world_xyz_m=args.reference_world,
        )
    output_payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "vision_result_json": str(result_path),
        "point_camera_source": point_source,
        "camera_pose_source_key": pose_key,
        "camera_pose_overridden": pose_overridden,
        "camera_pose_world_used": transform_to_dict(camera_pose),
        "box_camera_local_xyz_m": array_to_list(point_camera),
        "box_world_xyz_m": array_to_list(box_world),
        "formula": "box_world = R_world_camera @ box_camera_local + t_world_camera",
        "reference_world_xyz_m": array_to_list(args.reference_world),
        "camera_world_calibration": camera_world_calibration_to_dict(calibration),
        "camera_pose_world_calibrated_from_reference": (
            transform_to_dict(calibration.calibrated_camera_pose_world)
            if calibration is not None
            else None
        ),
        "predicted_object_world_xyz_m_calibrated": (
            array_to_list(calibration.calibrated_predicted_world_xyz_m)
            if calibration is not None
            else None
        ),
        "camera_to_world_translation_delta_m": (
            array_to_list(calibration.translation_delta_m) if calibration is not None else None
        ),
        "camera_to_world_calibration_residual_norm_m": (
            float(calibration.residual_norm_m) if calibration is not None else None
        ),
    }

    output_path = None
    if args.output_json:
        output_path = Path(args.output_json).expanduser()
        if not output_path.is_absolute():
            output_path = result_path.parent / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(output_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("========== camera_world_calibration ==========")
    print(f"vision result json      : {result_path}")
    print(f"point camera source     : {point_source}")
    print(f"point camera xyz [m]    : {_format_vec(point_camera)}")
    print(f"camera pose source key  : {pose_key}")
    print(f"camera pose overridden  : {pose_overridden}")
    print(f"camera world xyz [m]    : {_format_vec(camera_pose.translation_m)}")
    print(f"box world xyz [m]       : {_format_vec(box_world)}")
    if args.reference_world is not None and calibration is not None:
        print(f"reference world xyz [m] : {_format_vec(args.reference_world)}")
        print(
            "calib camera world [m]  : "
            f"{_format_vec(calibration.calibrated_camera_pose_world.translation_m)}"
        )
        print(f"translation delta [m]   : {_format_vec(calibration.translation_delta_m)}")
        print(
            "calib point world [m]   : "
            f"{_format_vec(calibration.calibrated_predicted_world_xyz_m)}"
        )
        print(f"residual norm [m]       : {calibration.residual_norm_m:.9f}")
    if output_path is not None:
        print(f"output json             : {output_path}")
    print("==============================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
