#!/usr/bin/env python3
"""Export and load the current Isaac Camera world pose."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

try:
    from .frames import FrameTransform
except ImportError:
    package_root = Path(__file__).resolve().parents[1]
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from vision.frames import FrameTransform


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_JSON = Path(__file__).resolve().parent / "vlm_test" / "latest_camera_pose_world.json"
CAMERA_PRIM_PATH_ENV = "VISION_CAMERA_PRIM_PATH"
CAMERA_QUERY_ENV = "VISION_CAMERA_QUERY"
CAMERA_POSE_OUTPUT_JSON_ENV = "VISION_CAMERA_POSE_OUTPUT_JSON"


def array_to_list(values) -> list[float]:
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


def frame_transform_from_dict(data: dict[str, Any]) -> FrameTransform:
    pose = data.get("camera_pose_world") if "camera_pose_world" in data else data
    if not isinstance(pose, dict):
        raise RuntimeError("camera pose JSON has no camera_pose_world object")
    return FrameTransform(
        target_frame=str(pose.get("target_frame") or "world"),
        source_frame=str(pose.get("source_frame") or "Camera"),
        stamp_sec=float(pose.get("stamp_sec") or 0.0),
        translation_m=tuple(float(v) for v in np.asarray(pose.get("xyz_m"), dtype=np.float64).reshape(3)),
        quaternion_xyzw=tuple(
            float(v)
            for v in np.asarray(pose.get("quaternion_xyzw"), dtype=np.float64).reshape(4)
        ),
    )


def load_camera_pose_json(path_text: str | Path) -> FrameTransform:
    path = Path(path_text).expanduser()
    data = json.loads(path.read_text(encoding="utf-8"))
    return frame_transform_from_dict(data)


def resolve_output_path(path_text: str | Path | None) -> Path:
    path = Path(path_text or DEFAULT_OUTPUT_JSON).expanduser()
    if not path.is_absolute():
        path = WORKSPACE_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _active_stage():
    try:
        import omni.usd
    except Exception as exc:
        raise RuntimeError(
            "No Isaac/Omniverse Python context is available. Run this module inside "
            "Isaac Script Editor to read the active USD stage Camera pose."
        ) from exc
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No active USD stage is available")
    return stage, omni


def _is_camera_like(prim, query: str) -> bool:
    query_lower = str(query or "Camera").lower()
    path_text = str(prim.GetPath()).lower()
    name_text = prim.GetName().lower()
    type_text = str(prim.GetTypeName()).lower()
    return (
        type_text == "camera"
        or name_text == query_lower
        or path_text.endswith("/" + query_lower)
        or query_lower in path_text
    )


def find_camera_prim(stage, omni, prim_path: str | None = None, query: str = "Camera"):
    if prim_path:
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            raise RuntimeError(f"Camera prim not found: {prim_path}")
        return prim

    try:
        selection = list(omni.usd.get_context().get_selection().get_selected_prim_paths())
    except Exception:
        selection = []
    for selected_path in selection:
        prim = stage.GetPrimAtPath(selected_path)
        if prim.IsValid() and _is_camera_like(prim, query):
            return prim

    candidates = []
    for prim in stage.Traverse():
        if prim.IsValid() and _is_camera_like(prim, query):
            type_rank = 0 if str(prim.GetTypeName()).lower() == "camera" else 1
            exact_rank = 0 if prim.GetName().lower() == str(query).lower() else 1
            candidates.append((type_rank, exact_rank, len(str(prim.GetPath())), str(prim.GetPath()), prim))
    if not candidates:
        raise RuntimeError(f"No Camera-like prim found for query={query!r}")
    candidates.sort(key=lambda item: item[:4])
    return candidates[0][-1]


def camera_pose_from_active_stage(
    prim_path: str | None = None,
    query: str = "Camera",
    target_frame: str = "world",
    source_frame: str | None = None,
) -> tuple[FrameTransform, str]:
    stage, omni = _active_stage()
    prim = find_camera_prim(stage, omni, prim_path=prim_path, query=query)

    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    matrix = cache.GetLocalToWorldTransform(prim)
    pos = matrix.ExtractTranslation()
    quat = matrix.ExtractRotationQuat()
    imag = quat.GetImaginary()
    transform = FrameTransform(
        target_frame=str(target_frame),
        source_frame=str(source_frame or prim.GetName() or query or "Camera"),
        stamp_sec=time.time(),
        translation_m=(float(pos[0]), float(pos[1]), float(pos[2])),
        quaternion_xyzw=(
            float(imag[0]),
            float(imag[1]),
            float(imag[2]),
            float(quat.GetReal()),
        ),
    )
    return transform, str(prim.GetPath())


def save_camera_pose_json(
    output_path: str | Path,
    transform: FrameTransform,
    prim_path: str,
    source: str = "isaac_active_stage",
) -> Path:
    path = resolve_output_path(output_path)
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": source,
        "camera_prim_path": prim_path,
        "camera_pose_world": transform_to_dict(transform),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read the active Isaac Camera prim world pose and save it as JSON."
    )
    parser.add_argument("--camera-prim-path", default=os.environ.get(CAMERA_PRIM_PATH_ENV))
    parser.add_argument("--camera-query", default=os.environ.get(CAMERA_QUERY_ENV, "Camera"))
    parser.add_argument("--target-frame", default="world")
    parser.add_argument("--source-frame", default=None)
    parser.add_argument(
        "--output-json",
        default=os.environ.get(CAMERA_POSE_OUTPUT_JSON_ENV, str(DEFAULT_OUTPUT_JSON)),
    )
    return parser.parse_known_args()[0]


def _format_vec(values) -> str:
    return "[" + ", ".join(f"{float(v):.6f}" for v in np.asarray(values).reshape(-1)) + "]"


def main() -> int:
    args = parse_args()
    try:
        transform, prim_path = camera_pose_from_active_stage(
            prim_path=args.camera_prim_path,
            query=args.camera_query,
            target_frame=args.target_frame,
            source_frame=args.source_frame,
        )
    except Exception as exc:
        print("[CAMERA POSE ERROR]", exc)
        print("[HINT] Isaac Script Editor example:")
        print(
            'exec(open("/home/yoonsik/cobot3_ws/isaacpjt/vision/camera_pose_world.py").read())'
        )
        return 1

    output_path = save_camera_pose_json(args.output_json, transform, prim_path)
    xyz, rpy = transform.xyz_rpy_deg()
    print("========== camera_pose_world ==========")
    print(f"camera prim path     : {prim_path}")
    print(f"camera world xyz [m] : {_format_vec(xyz)}")
    print(f"camera rpy [deg]     : {_format_vec(rpy)}")
    print(f"output json          : {output_path}")
    print("=======================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
