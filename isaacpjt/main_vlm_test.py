#!/usr/bin/env python3
"""YOLOE-seg VLM test: segment object and compare world XY with asset pose."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Sequence

import cv2
import numpy as np


def set_ros_environment_defaults() -> None:
    """Keep this test on the same ROS graph as Isaac/Nav2."""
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
from rclpy.node import Node
from rclpy.utilities import remove_ros_args

from vision.frames import (
    DEFAULT_AMR_FRAME,
    DEFAULT_AMR_ODOM_TOPIC,
    DEFAULT_CAMERA_INFO_TOPIC,
    DEFAULT_DEPTH_TOPIC,
    DEFAULT_END_EFFECTOR_FRAME,
    DEFAULT_RGB_TOPIC,
    DEFAULT_WORLD_FRAME,
    VisionFrameClient,
    format_vec,
    pixel_to_world_on_z_plane,
)
from vision.vlm import (
    DEFAULT_YOLOE_SEG_MODEL,
    SegmentationDetection,
    YoloeSegmentationClient,
    save_segmentation_overlay,
)


DEFAULT_OBJECT_Z_M = 0.022
DEFAULT_VLM_TEST_DIR = Path(__file__).resolve().parent / "vision" / "vlm_test"


@dataclass(frozen=True)
class VlmTestResult:
    detection: SegmentationDetection
    predicted_world_xyz: np.ndarray
    asset_world_xyz: np.ndarray | None
    xy_error_m: np.ndarray | None
    xy_error_norm_m: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb-topic", default=DEFAULT_RGB_TOPIC)
    parser.add_argument("--depth-topic", default=DEFAULT_DEPTH_TOPIC)
    parser.add_argument("--camera-info-topic", default=DEFAULT_CAMERA_INFO_TOPIC)
    parser.add_argument("--amr-odom-topic", default=DEFAULT_AMR_ODOM_TOPIC)
    parser.add_argument("--world-frame", default=DEFAULT_WORLD_FRAME)
    parser.add_argument("--camera-frame", default=None)
    parser.add_argument("--end-effector-frame", default=DEFAULT_END_EFFECTOR_FRAME)
    parser.add_argument("--amr-frame", default=DEFAULT_AMR_FRAME)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--lookup-timeout", type=float, default=0.3)
    parser.add_argument("--warmup-sec", type=float, default=2.0)

    parser.add_argument("--image", default=None, help="Optional RGB/RGBA test image path")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_VLM_TEST_DIR),
        help="YOLOE result directory. Files are always written under this folder.",
    )
    parser.add_argument(
        "--save-overlay",
        default=None,
        help="Optional overlay filename. Only the filename is used; it is saved under --output-dir.",
    )
    parser.add_argument("--model", default=DEFAULT_YOLOE_SEG_MODEL)
    parser.add_argument("--classes", nargs="+", default=["object"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=10)
    parser.add_argument("--mock-mask-center", nargs=2, type=float, metavar=("U", "V"))

    parser.add_argument("--object-world-z", type=float, default=DEFAULT_OBJECT_Z_M)
    parser.add_argument("--object-world-z-mm", type=float, default=None)
    parser.add_argument("--asset-world", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--asset-world-xy", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--asset-prim-path", default=None)
    parser.add_argument(
        "--asset-usd-file",
        default=None,
        help="Optional local USD file used with --asset-prim-path outside Isaac Python.",
    )
    return parser.parse_args(remove_ros_args()[1:])


def get_asset_world_from_args(args: argparse.Namespace) -> np.ndarray | None:
    if args.asset_world is not None:
        return np.asarray(args.asset_world, dtype=np.float64)
    if args.asset_world_xy is not None:
        return np.array(
            [
                float(args.asset_world_xy[0]),
                float(args.asset_world_xy[1]),
                object_world_z_from_args(args),
            ],
            dtype=np.float64,
        )
    if args.asset_prim_path and args.asset_usd_file:
        return get_asset_world_from_usd_file(args.asset_usd_file, args.asset_prim_path)
    if args.asset_prim_path:
        return get_asset_world_from_prim(args.asset_prim_path)
    return None


def get_asset_world_from_usd_file(usd_file: str | Path, prim_path: str) -> np.ndarray:
    """Read a prim world translation from a local USD file using usd-core/pxr."""
    try:
        from pxr import Usd, UsdGeom
    except Exception as exc:
        raise RuntimeError(
            "--asset-usd-file requires the pxr package. Install usd-core or run inside Isaac Python."
        ) from exc

    stage_path = Path(usd_file).expanduser()
    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD file: {stage_path}")
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Prim not found in {stage_path}: {prim_path}")

    # Some referenced/payload object prims in binary USDs are schema-less in a
    # plain usd-core process, so XformCache can miss their local xform. Compose
    # ordered xform ops manually along the ancestor chain.
    chain = []
    current = prim
    while current and current.IsValid() and current.GetPath().pathString != "/":
        chain.append(current)
        current = current.GetParent()

    matrix = None
    for item in reversed(chain):
        if not UsdGeom.Xformable(item):
            continue
        local = UsdGeom.Xformable(item).GetLocalTransformation()
        matrix = local if matrix is None else local * matrix

    if matrix is None:
        raise RuntimeError(f"Prim has no xform ops: {prim_path}")
    translation = matrix.ExtractTranslation()
    return np.asarray([translation[0], translation[1], translation[2]], dtype=np.float64)


def get_asset_world_from_prim(prim_path: str) -> np.ndarray:
    """Read a USD prim world bbox center when running inside Isaac Python."""
    try:
        import omni.usd
        from pxr import Usd, UsdGeom
    except Exception as exc:
        raise RuntimeError(
            "--asset-prim-path requires Isaac/Omniverse Python. "
            "Use --asset-world X Y Z from a normal ROS Python terminal."
        ) from exc

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No active USD stage is available")
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Prim not found: {prim_path}")

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
        useExtentsHint=True,
    )
    bbox = bbox_cache.ComputeWorldBound(prim).ComputeAlignedBox()
    bbox_min = np.asarray(bbox.GetMin(), dtype=np.float64)
    bbox_max = np.asarray(bbox.GetMax(), dtype=np.float64)
    return 0.5 * (bbox_min + bbox_max)


def object_world_z_from_args(args: argparse.Namespace) -> float:
    if args.object_world_z_mm is not None:
        return float(args.object_world_z_mm) / 1000.0
    return float(args.object_world_z)


def output_dir_from_args(args: argparse.Namespace) -> Path:
    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def safe_filename_part(text: object, fallback: str = "value") -> str:
    value = str(text)
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-")
    return value or fallback


def yoloe_run_stem(args: argparse.Namespace) -> str:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    model_name = safe_filename_part(Path(args.model).stem, "model")
    class_name = safe_filename_part("_".join(args.classes), "prompt")
    return f"yoloe_{timestamp}_{model_name}_{class_name}"


def output_path_in_vlm_test(
    output_dir: Path,
    requested_path: str | None,
    default_name: str,
) -> Path:
    if requested_path:
        filename = Path(requested_path).name
    else:
        filename = default_name
    return output_dir / filename


def wait_for_inputs(
    node: Node,
    frame_client: VisionFrameClient,
    args: argparse.Namespace,
) -> bool:
    deadline = time.monotonic() + max(0.1, float(args.timeout))
    warmup_deadline = min(deadline, time.monotonic() + max(0.0, float(args.warmup_sec)))

    while rclpy.ok() and time.monotonic() < warmup_deadline:
        rclpy.spin_once(node, timeout_sec=0.1)

    while rclpy.ok() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if frame_client.latest_camera_info is None:
            continue
        if args.image is None and frame_client.latest_rgb is None:
            continue
        poses = frame_client.get_named_poses(
            world_frame=args.world_frame,
            end_effector_frame=args.end_effector_frame,
            rgb_frame=args.camera_frame,
            depth_frame=args.camera_frame,
            amr_frame=args.amr_frame,
            timeout_sec=args.lookup_timeout,
        )
        if all(result.available for result in poses.values()):
            return True
    return False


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


def run_segmentation(
    image_rgb: np.ndarray,
    args: argparse.Namespace,
) -> list[SegmentationDetection]:
    if args.mock_mask_center is not None:
        u, v = args.mock_mask_center
        return [
            SegmentationDetection(
                label="mock_object",
                confidence=1.0,
                class_id=0,
                bbox_xyxy=(u - 5.0, v - 5.0, u + 5.0, v + 5.0),
                mask_center_uv=(float(u), float(v)),
                mask_area_px=100,
            )
        ]

    segmenter = YoloeSegmentationClient(
        model_path=args.model,
        classes=args.classes,
        device=args.device,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
    )
    return segmenter.detect(image_rgb)


def compute_result(
    detection: SegmentationDetection,
    frame_client: VisionFrameClient,
    args: argparse.Namespace,
    asset_world_xyz: np.ndarray | None,
    image_width: int,
    image_height: int,
) -> VlmTestResult:
    camera_info = frame_client.latest_camera_info
    if camera_info is None:
        raise RuntimeError("CameraInfo is required before computing world coordinates")

    camera_pose = frame_client.get_rgb_camera_pose_in_world(
        world_frame=args.world_frame,
        rgb_frame=args.camera_frame,
        timeout_sec=args.lookup_timeout,
    )
    predicted_world = pixel_to_world_on_z_plane(
        uv=detection.mask_center_uv,
        camera_info=camera_info,
        camera_pose_world=camera_pose,
        world_z_m=object_world_z_from_args(args),
        image_width=int(image_width),
        image_height=int(image_height),
    )

    xy_error = None
    xy_error_norm = None
    if asset_world_xyz is not None:
        xy_error = predicted_world[:2] - asset_world_xyz[:2]
        xy_error_norm = float(np.linalg.norm(xy_error))

    return VlmTestResult(
        detection=detection,
        predicted_world_xyz=predicted_world,
        asset_world_xyz=asset_world_xyz,
        xy_error_m=xy_error,
        xy_error_norm_m=xy_error_norm,
    )


def print_pose_summary(frame_client: VisionFrameClient, args: argparse.Namespace) -> None:
    poses = frame_client.get_named_poses(
        world_frame=args.world_frame,
        end_effector_frame=args.end_effector_frame,
        rgb_frame=args.camera_frame,
        depth_frame=args.camera_frame,
        amr_frame=args.amr_frame,
        timeout_sec=args.lookup_timeout,
    )
    for key in ("end_effector", "camera_rgb", "camera_depth", "amr"):
        pose_result = poses[key]
        if pose_result.pose is None:
            print(f"{key} unavailable: {pose_result.error}")
            continue
        xyz, rpy = pose_result.pose.xyz_rpy_deg()
        print(f"{key} frame={pose_result.frame_id}")
        print(f"  xyz [m]  : {format_vec(xyz)}")
        print(f"  rpy [deg]: {format_vec(rpy)}")


def print_result(result: VlmTestResult) -> None:
    det = result.detection
    print("========== VLM/YOLOE segmentation result ==========")
    print(f"label/conf          : {det.label} / {det.confidence:.4f}")
    print(f"bbox xyxy [px]      : {format_vec(det.bbox_xyxy)}")
    print(f"mask center uv [px] : {format_vec(det.mask_center_uv)}")
    print(f"mask area [px]      : {det.mask_area_px}")
    print(f"pred world xyz [m]  : {format_vec(result.predicted_world_xyz)}")
    if result.asset_world_xyz is not None:
        print(f"asset world xyz [m] : {format_vec(result.asset_world_xyz)}")
    if result.xy_error_m is not None:
        print(f"xy error [m]        : {format_vec(result.xy_error_m)}")
        print(f"xy error norm [m]   : {result.xy_error_norm_m:.6f}")
    print("===================================================")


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


def result_to_dict(result: VlmTestResult) -> dict[str, object]:
    return {
        "selected_detection": detection_to_dict(result.detection),
        "predicted_world_xyz_m": result.predicted_world_xyz.astype(float).tolist(),
        "asset_world_xyz_m": (
            result.asset_world_xyz.astype(float).tolist()
            if result.asset_world_xyz is not None
            else None
        ),
        "xy_error_m": (
            result.xy_error_m.astype(float).tolist() if result.xy_error_m is not None else None
        ),
        "xy_error_norm_m": result.xy_error_norm_m,
    }


def pose_summary_to_dict(frame_client: VisionFrameClient, args: argparse.Namespace) -> dict[str, object]:
    poses = frame_client.get_named_poses(
        world_frame=args.world_frame,
        end_effector_frame=args.end_effector_frame,
        rgb_frame=args.camera_frame,
        depth_frame=args.camera_frame,
        amr_frame=args.amr_frame,
        timeout_sec=args.lookup_timeout,
    )
    summary: dict[str, object] = {}
    for key, pose_result in poses.items():
        item: dict[str, object] = {
            "frame_id": pose_result.frame_id,
            "available": pose_result.available,
            "error": pose_result.error,
        }
        if pose_result.pose is not None:
            xyz, rpy = pose_result.pose.xyz_rpy_deg()
            item["xyz_m"] = list(xyz)
            item["rpy_deg"] = list(rpy)
            item["target_frame"] = pose_result.pose.target_frame
        summary[key] = item
    return summary


def save_detection_masks(
    detections: Sequence[SegmentationDetection],
    output_dir: Path,
    stem: str,
) -> list[Path]:
    mask_paths: list[Path] = []
    for idx, detection in enumerate(detections):
        if detection.mask is None:
            continue
        label = safe_filename_part(detection.label, "label")
        output_path = output_dir / f"{stem}_mask_{idx:02d}_{label}.png"
        cv2.imwrite(str(output_path), (np.asarray(detection.mask) > 0).astype(np.uint8) * 255)
        mask_paths.append(output_path)
    return mask_paths


def save_yoloe_run_json(
    output_path: Path,
    args: argparse.Namespace,
    image_rgb: np.ndarray,
    detections: Sequence[SegmentationDetection],
    overlay_path: Path,
    mask_paths: Sequence[Path],
    pose_summary: dict[str, object],
    result: VlmTestResult | None,
) -> None:
    image_height, image_width = image_rgb.shape[:2]
    payload = {
        "model": args.model,
        "classes": list(args.classes),
        "image": args.image,
        "image_size_wh": [int(image_width), int(image_height)],
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "object_world_z_m": object_world_z_from_args(args),
        "world_frame": args.world_frame,
        "camera_frame": args.camera_frame,
        "asset_world": args.asset_world,
        "asset_world_xy": args.asset_world_xy,
        "asset_prim_path": args.asset_prim_path,
        "asset_usd_file": args.asset_usd_file,
        "detections": [detection_to_dict(item) for item in detections],
        "selected_result": result_to_dict(result) if result is not None else None,
        "pose_summary": pose_summary,
        "overlay_path": str(overlay_path),
        "mask_paths": [str(path) for path in mask_paths],
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def select_input_image(frame_client: VisionFrameClient, bridge: CvBridge, args: argparse.Namespace) -> np.ndarray:
    if args.image is not None:
        return load_rgb_image(args.image)

    rgb_msg = frame_client.latest_rgb
    if rgb_msg is None:
        raise RuntimeError("RGB message disappeared before segmentation")
    return bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="rgb8")


def main() -> int:
    args = parse_args()
    output_dir = output_dir_from_args(args)
    run_stem = yoloe_run_stem(args)
    overlay_path = output_path_in_vlm_test(
        output_dir,
        args.save_overlay,
        f"{run_stem}_overlay.png",
    )
    result_json_path = output_dir / f"{run_stem}_result.json"
    asset_world_xyz = get_asset_world_from_args(args)

    if not rclpy.ok():
        rclpy.init()
    node = Node("main_vlm_test")
    frame_client = VisionFrameClient(
        node,
        camera_info_topic=args.camera_info_topic,
        rgb_topic=args.rgb_topic,
        depth_topic=args.depth_topic,
        amr_odom_topic=args.amr_odom_topic,
    )
    bridge = CvBridge()

    try:
        if not wait_for_inputs(node, frame_client, args):
            node.get_logger().error("Timed out waiting for RGB/CameraInfo/TF inputs.")
            return 1

        print_pose_summary(frame_client, args)
        pose_summary = pose_summary_to_dict(frame_client, args)
        image_rgb = select_input_image(frame_client, bridge, args)

        detections = run_segmentation(image_rgb, args)
        saved_overlay_path = save_segmentation_overlay(image_rgb, detections, overlay_path)
        mask_paths = save_detection_masks(detections, output_dir, run_stem)
        if not detections:
            node.get_logger().warning("No segmented object was detected.")
            save_yoloe_run_json(
                result_json_path,
                args,
                image_rgb,
                detections,
                saved_overlay_path,
                mask_paths,
                pose_summary,
                None,
            )
            print(f"overlay saved      : {saved_overlay_path}")
            print(f"result json saved  : {result_json_path}")
            return 2
        print(f"segmentation count : {len(detections)}")
        print(f"overlay saved      : {saved_overlay_path}")
        for mask_path in mask_paths:
            print(f"mask saved         : {mask_path}")

        image_height, image_width = image_rgb.shape[:2]
        result = compute_result(
            detections[0],
            frame_client,
            args,
            asset_world_xyz,
            image_width=image_width,
            image_height=image_height,
        )
        save_yoloe_run_json(
            result_json_path,
            args,
            image_rgb,
            detections,
            saved_overlay_path,
            mask_paths,
            pose_summary,
            result,
        )
        print(f"result json saved  : {result_json_path}")
        print_result(result)
        return 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
