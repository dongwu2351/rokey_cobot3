#!/usr/bin/env python3
"""Compare a saved box camera-local estimate against an actual world position."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

try:
    from .camera_pose_world import load_camera_pose_json, transform_to_dict
    from .camera_world_calibration import camera_pose_from_result_payload
except ImportError:
    package_root = Path(__file__).resolve().parents[1]
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from vision.camera_pose_world import load_camera_pose_json, transform_to_dict
    from vision.camera_world_calibration import camera_pose_from_result_payload


def array_to_list(values: Sequence[float] | np.ndarray | None) -> list[float] | None:
    if values is None:
        return None
    return [float(value) for value in np.asarray(values, dtype=np.float64).reshape(-1)]


def _np3(values: Any, name: str) -> np.ndarray:
    if values is None:
        raise RuntimeError(f"{name} is missing")
    return np.asarray(values, dtype=np.float64).reshape(3)


def load_json(path_text: str | Path) -> dict[str, Any]:
    path = Path(path_text).expanduser()
    return json.loads(path.read_text(encoding="utf-8"))


def selected_detection(payload: dict[str, Any]) -> dict[str, Any]:
    selected = payload.get("selected_result")
    if not isinstance(selected, dict):
        raise RuntimeError("vision result JSON has no selected_result object")
    return selected


def camera_points_from_selected_result(selected: dict[str, Any]) -> list[tuple[str, np.ndarray, dict[str, Any]]]:
    points: list[tuple[str, np.ndarray, dict[str, Any]]] = []

    surface = selected.get("surface_slice_estimate")
    if isinstance(surface, dict) and surface.get("pick_camera_xyz_m") is not None:
        points.append(
            (
                "surface_slice",
                _np3(surface.get("pick_camera_xyz_m"), "surface_slice_estimate.pick_camera_xyz_m"),
                surface,
            )
        )

    bbox = selected.get("bbox_center_estimate")
    if isinstance(bbox, dict) and bbox.get("point_camera_xyz_m") is not None:
        points.append(
            (
                "bbox_center",
                _np3(bbox.get("point_camera_xyz_m"), "bbox_center_estimate.point_camera_xyz_m"),
                bbox,
            )
        )

    if not points:
        raise RuntimeError(
            "selected_result has no camera-local estimate. Expected "
            "surface_slice_estimate.pick_camera_xyz_m or bbox_center_estimate.point_camera_xyz_m."
        )
    return points


def resolve_output_path(output_json: str | None, vision_result_json: str | Path) -> Path:
    if output_json:
        path = Path(output_json).expanduser()
        if not path.is_absolute():
            path = Path(vision_result_json).expanduser().parent / path
    else:
        stem = Path(vision_result_json).expanduser().stem
        path = Path(vision_result_json).expanduser().parent / f"{stem}_world_compare.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply a Camera world pose to saved box camera-local coordinates and "
            "write a JSON comparison against an actual box world coordinate."
        )
    )
    parser.add_argument("--vision-result-json", required=True)
    parser.add_argument(
        "--camera-pose-json",
        default=None,
        help=(
            "Camera pose JSON exported by vision.camera_pose_world. If omitted, "
            "camera_pose_world inside --vision-result-json is used."
        ),
    )
    parser.add_argument("--actual-world", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--estimate-kind",
        choices=("auto", "surface-slice", "bbox-center", "all"),
        default="auto",
        help="Which saved camera-local estimate to compare.",
    )
    parser.add_argument("--output-json", default=None)
    return parser.parse_args()


def compare_estimates(args: argparse.Namespace) -> dict[str, Any]:
    vision_path = Path(args.vision_result_json).expanduser()
    vision_payload = load_json(vision_path)
    selected = selected_detection(vision_payload)
    actual_world = _np3(args.actual_world, "actual_world")

    if args.camera_pose_json:
        camera_pose = load_camera_pose_json(args.camera_pose_json)
        camera_pose_source = str(Path(args.camera_pose_json).expanduser())
    else:
        camera_pose = camera_pose_from_result_payload(vision_payload)
        camera_pose_source = f"{vision_path}:camera_pose_world"

    points = camera_points_from_selected_result(selected)
    if args.estimate_kind == "surface-slice":
        points = [item for item in points if item[0] == "surface_slice"]
    elif args.estimate_kind == "bbox-center":
        points = [item for item in points if item[0] == "bbox_center"]
    elif args.estimate_kind == "auto":
        points = [points[0]]

    if not points:
        raise RuntimeError(f"No saved estimate matches --estimate-kind {args.estimate_kind!r}")

    comparisons = []
    for kind, point_camera, metadata in points:
        estimated_world = camera_pose.transform_point(point_camera)
        delta = estimated_world - actual_world
        comparisons.append(
            {
                "estimate_kind": kind,
                "point_camera_xyz_m": array_to_list(point_camera),
                "estimated_world_xyz_m": array_to_list(estimated_world),
                "actual_world_xyz_m": array_to_list(actual_world),
                "delta_estimated_minus_actual_xyz_m": array_to_list(delta),
                "abs_delta_xyz_m": array_to_list(np.abs(delta)),
                "error_norm_m": float(np.linalg.norm(delta)),
                "error_norm_mm": float(np.linalg.norm(delta) * 1000.0),
                "source_metadata": metadata,
            }
        )

    detection = selected.get("selected_detection") or {}
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "vision_result_json": str(vision_path),
        "camera_pose_source": camera_pose_source,
        "camera_pose_world": transform_to_dict(camera_pose),
        "selected_detection_index": selected.get("selected_detection_index"),
        "selected_detection": detection,
        "actual_world_xyz_m": array_to_list(actual_world),
        "comparisons": comparisons,
        "best_comparison": min(comparisons, key=lambda item: float(item["error_norm_m"])),
    }


def _format_vec(values: Sequence[float] | np.ndarray) -> str:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return "[" + ", ".join(f"{float(value):.6f}" for value in arr) + "]"


def main() -> int:
    args = parse_args()
    try:
        payload = compare_estimates(args)
    except Exception as exc:
        print("[BOX WORLD COMPARE ERROR]", exc)
        return 1

    output_path = resolve_output_path(args.output_json, args.vision_result_json)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    best = payload["best_comparison"]
    print("========== box_world_compare ==========")
    print(f"vision result json : {payload['vision_result_json']}")
    print(f"camera pose source : {payload['camera_pose_source']}")
    print(f"estimate kind      : {best['estimate_kind']}")
    print(f"estimated world [m]: {_format_vec(best['estimated_world_xyz_m'])}")
    print(f"actual world [m]   : {_format_vec(best['actual_world_xyz_m'])}")
    print(f"delta [m]          : {_format_vec(best['delta_estimated_minus_actual_xyz_m'])}")
    print(f"error norm [m]     : {best['error_norm_m']:.9f}")
    print(f"error norm [mm]    : {best['error_norm_mm']:.6f}")
    print(f"output json        : {output_path}")
    print("=======================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
