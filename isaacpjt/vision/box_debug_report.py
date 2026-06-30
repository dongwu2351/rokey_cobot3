#!/usr/bin/env python3
"""Detailed logging helpers for box RGB-D world-coordinate estimates."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .surface_slice_pick import SurfaceSliceEstimate, surface_slice_to_dict
from .surface_slice_size import surface_slice_size_to_dict


def _array_to_list(values: Sequence[float] | np.ndarray | None) -> list[float] | None:
    if values is None:
        return None
    return [float(value) for value in np.asarray(values, dtype=np.float64).reshape(-1)]


def _format_vec(values: Sequence[float] | np.ndarray | None, precision: int = 6) -> str:
    if values is None:
        return "None"
    return "[" + ", ".join(f"{float(value):.{precision}f}" for value in _array_to_list(values)) + "]"


def _format_matrix(matrix: Sequence[Sequence[float]] | np.ndarray) -> str:
    arr = np.asarray(matrix, dtype=np.float64)
    rows = []
    for row in arr:
        rows.append("  [" + ", ".join(f"{float(value): .9f}" for value in row) + "]")
    return "\n".join(rows)


def _message_frame_id(msg: object | None) -> str | None:
    return getattr(getattr(msg, "header", None), "frame_id", None)


def _message_size_wh(msg: object | None, fallback_shape: Sequence[int] | None = None) -> list[int] | None:
    width = getattr(msg, "width", None)
    height = getattr(msg, "height", None)
    if width is not None and height is not None:
        return [int(width), int(height)]
    if fallback_shape is not None and len(fallback_shape) >= 2:
        return [int(fallback_shape[1]), int(fallback_shape[0])]
    return None


def _uv_distance_px(a_uv: Sequence[float] | None, b_uv: Sequence[float] | None) -> float | None:
    if a_uv is None or b_uv is None:
        return None
    a = np.asarray(a_uv, dtype=np.float64).reshape(2)
    b = np.asarray(b_uv, dtype=np.float64).reshape(2)
    return float(np.linalg.norm(a - b))


def _camera_to_world_dict(camera_pose_world) -> dict[str, object]:
    matrix = np.asarray(camera_pose_world.matrix, dtype=np.float64)
    rotation = np.asarray(camera_pose_world.rotation_matrix, dtype=np.float64)
    return {
        "matrix_4x4": matrix.tolist(),
        "rotation_matrix_3x3": rotation.tolist(),
        "translation_xyz_m": _array_to_list(camera_pose_world.translation_m),
        "quaternion_xyzw": _array_to_list(camera_pose_world.quaternion_xyzw),
        "rpy_deg": _array_to_list(camera_pose_world.rpy_deg),
        "target_frame": camera_pose_world.target_frame,
        "source_frame": camera_pose_world.source_frame,
        "stamp_sec": float(camera_pose_world.stamp_sec),
        "meaning": "point_world = camera_to_world_matrix_4x4 * point_camera_homogeneous",
    }


def _detection_dict(live) -> dict[str, object]:
    from .box_coordinate_estimator import bbox_center_uv, detection_to_dict

    result = live.result
    selected = result.selection.detection
    image_height, image_width = live.image_rgb.shape[:2]
    image_center_uv = [0.5 * float(image_width), 0.5 * float(image_height)]
    selected_data = detection_to_dict(selected)
    selected_data.update(
        {
            "image_center_uv": image_center_uv,
            "bbox_center_distance_to_image_center_px": _uv_distance_px(
                selected_data.get("bbox_center_uv"),
                image_center_uv,
            ),
            "mask_center_distance_to_image_center_px": _uv_distance_px(
                selected_data.get("mask_center_uv"),
                image_center_uv,
            ),
        }
    )
    return {
        "detection_count": int(len(result.detections)),
        "qualified_detection_count": int(result.selection.qualified_detection_count),
        "selected_detection_index": int(result.selection.selected_index),
        "min_select_conf": float(result.selection.min_select_conf),
        "selection_fallback_reason": result.selection.fallback_reason,
        "image_center_uv": image_center_uv,
        "selected_detection": selected_data,
        "all_detections": [detection_to_dict(item) for item in result.detections],
        "selected_bbox_center_uv": [float(value) for value in bbox_center_uv(selected)],
        "selected_mask_center_uv": [float(value) for value in selected.mask_center_uv],
    }


def _bbox_center_debug_dict(live) -> dict[str, object]:
    from .box_coordinate_estimator import (
        BboxCenterEstimate,
        bbox_estimate_to_dict,
        estimate_bbox_center_world,
    )

    result = live.result
    image_height, image_width = live.image_rgb.shape[:2]
    if isinstance(result.estimate, BboxCenterEstimate):
        estimate = result.estimate
        source = "estimate_mode_bbox_center"
    else:
        estimate = estimate_bbox_center_world(
            detection=result.selection.detection,
            depth_m=live.depth_m,
            camera_info=live.camera_info,
            camera_pose_world=live.camera_pose_world,
            image_width=int(image_width),
            image_height=int(image_height),
            depth_window_px=result.depth_window_px,
            min_depth_m=result.min_depth_m,
            max_depth_m=result.max_depth_m,
            camera_ray_convention=result.camera_ray_convention,
        )
        source = "recomputed_for_debug_from_selected_bbox_center"

    data = bbox_estimate_to_dict(estimate)
    data.update(
        {
            "source": source,
            "local_camera_xyz_m": data["point_camera_xyz_m"],
            "world_xyz_m": data["point_world_xyz_m"],
            "depth_sampling_rule": (
                "median valid depth around selected bbox center using depth_window_px"
            ),
        }
    )
    return data


def _safe_bbox_center_debug_dict(live) -> dict[str, object]:
    try:
        return _bbox_center_debug_dict(live)
    except Exception as exc:
        return {
            "status": "error",
            "message": str(exc),
            "depth_sampling_rule": "bbox center debug point could not be computed",
        }


def _surface_slice_debug_dict(live) -> dict[str, object] | None:
    estimate = live.result.estimate
    if not isinstance(estimate, SurfaceSliceEstimate):
        return None

    data = surface_slice_to_dict(estimate)
    data.update(
        {
            "local_camera_xyz_m": data["pick_camera_xyz_m"],
            "world_xyz_m": data["pick_world_xyz_m"],
            "highest_z_point": {
                "pixel_uv": data["max_world_z_pixel_uv"],
                "local_camera_xyz_m": data["max_world_z_camera_xyz_m"],
                "world_xyz_m": data["max_world_z_world_xyz_m"],
                "world_z_m": data["max_world_z_m"],
            },
            "xy_selection_rule": (
                "Convert every valid selected-mask depth pixel to world XYZ, "
                "find max world z, keep points with world_z >= "
                "max_world_z_m - slice_tolerance_m, then mean only those world x/y values."
            ),
            "z_selection_rule": "Final z is max_world_z_m from the selected segmentation mask.",
            "selected_xy_world_m": [
                float(estimate.pick_world_xyz_m[0]),
                float(estimate.pick_world_xyz_m[1]),
            ],
            "selected_z_world_m": float(estimate.max_world_z_m),
        }
    )
    return data


def _surface_slice_size_debug_dict(live) -> dict[str, object] | None:
    measurement = getattr(live.result, "surface_slice_size_measurement", None)
    if measurement is None:
        return None
    data = surface_slice_size_to_dict(measurement)
    data.update(
        {
            "size_rule": (
                "Measure only the top surface slice: valid selected-mask points "
                "with world_z >= max_world_z_m - slice_tolerance_m."
            ),
            "axis_aligned_rule": (
                "World X/Y min-max extent of the top slice, sensitive to object yaw."
            ),
            "pca_rule": (
                "Principal-axis length/width of the top slice, better for rotated objects."
            ),
        }
    )
    return data


def _xy_compare_dict(live) -> dict[str, object] | None:
    result = live.result
    if result.reference_world_xyz_m is None:
        return None
    predicted = np.asarray(result.predicted_object_world_xyz_m, dtype=np.float64).reshape(3)
    reference = np.asarray(result.reference_world_xyz_m, dtype=np.float64).reshape(3)
    delta_xy = predicted[:2] - reference[:2]
    error_xy = float(np.linalg.norm(delta_xy))
    return {
        "reference_xy_m": _array_to_list(reference[:2]),
        "predicted_xy_m": _array_to_list(predicted[:2]),
        "delta_xy_m": _array_to_list(delta_xy),
        "abs_delta_xy_m": _array_to_list(np.abs(delta_xy)),
        "error_xy_m": error_xy,
        "error_xy_mm": error_xy * 1000.0,
    }


def box_debug_report_to_dict(live) -> dict[str, object]:
    """Return a detailed JSON-friendly report for one live box estimate."""
    result = live.result
    image_height, image_width = live.image_rgb.shape[:2]
    depth_arr = np.asarray(live.depth_m)
    depth_shape = depth_arr.shape[:2] if depth_arr.ndim >= 2 else None
    surface_slice = _surface_slice_debug_dict(live)
    surface_size = _surface_slice_size_debug_dict(live)
    center_point = _safe_bbox_center_debug_dict(live)
    return {
        "status": "ok",
        "image": {
            "rgb_size_wh": [int(image_width), int(image_height)],
            "depth_size_wh": _message_size_wh(live.depth_msg, depth_shape),
            "depth_encoding": getattr(live.depth_msg, "encoding", None),
            "rgb_frame_id": _message_frame_id(live.rgb_msg),
            "depth_frame_id": _message_frame_id(live.depth_msg),
            "camera_info_frame_id": _message_frame_id(live.camera_info),
        },
        "camera_pose_world_source": live.camera_pose_world_source,
        "camera_to_world": _camera_to_world_dict(live.camera_pose_world),
        "raw_tf_camera_to_world": (
            _camera_to_world_dict(live.raw_tf_camera_pose_world)
            if live.raw_tf_camera_pose_world is not None
            else None
        ),
        "detection": _detection_dict(live),
        "bbox_center_point": center_point,
        "segmentation_surface_slice": surface_slice,
        "surface_slice_size_measurement": surface_size,
        "final_estimate": {
            "estimate_mode": result.estimate_mode,
            "camera_ray_convention": result.camera_ray_convention,
            "predicted_object_local_camera_xyz_m": _array_to_list(
                result.predicted_object_camera_xyz_m
            ),
            "predicted_object_world_xyz_m": _array_to_list(
                result.predicted_object_world_xyz_m
            ),
        },
        "xy_compare": _xy_compare_dict(live),
    }


def format_box_debug_report(live) -> str:
    """Format the detailed report for terminal logs."""
    report = box_debug_report_to_dict(live)
    detection = report["detection"]
    selected = detection["selected_detection"]
    camera_to_world = report["camera_to_world"]
    center = report["bbox_center_point"]
    surface = report["segmentation_surface_slice"]
    surface_size = report["surface_slice_size_measurement"]
    final = report["final_estimate"]
    xy_compare = report["xy_compare"]

    lines = [
        "========== BOX VISION DEBUG REPORT ==========",
        "[image/input]",
        f"rgb_size_wh                    : {report['image']['rgb_size_wh']}",
        f"depth_size_wh                  : {report['image']['depth_size_wh']}",
        f"frames                         : rgb={report['image']['rgb_frame_id']}, "
        f"depth={report['image']['depth_frame_id']}, "
        f"info={report['image']['camera_info_frame_id']}",
        "",
        "[detection]",
        f"detection_count                : {detection['detection_count']}",
        f"qualified_detection_count      : {detection['qualified_detection_count']}",
        f"selected_detection_index       : {detection['selected_detection_index']}",
        f"selected_label/conf            : {selected['label']} / {selected['confidence']:.6f}",
        f"bbox_xyxy                      : {_format_vec(selected['bbox_xyxy'], 2)}",
        f"bbox_center_uv                 : {_format_vec(selected['bbox_center_uv'], 2)}",
        f"mask_center_uv                 : {_format_vec(selected['mask_center_uv'], 2)}",
        f"mask_area_px                   : {selected['mask_area_px']}",
        f"image_center_uv                : {_format_vec(detection['image_center_uv'], 2)}",
        "bbox_center_distance_to_center : "
        f"{selected['bbox_center_distance_to_image_center_px']:.3f} px",
        "mask_center_distance_to_center : "
        f"{selected['mask_center_distance_to_image_center_px']:.3f} px",
        "",
        "[camera_to_world]",
        f"source                         : {report['camera_pose_world_source']}",
        f"translation_xyz_m              : {_format_vec(camera_to_world['translation_xyz_m'])}",
        f"quaternion_xyzw                : {_format_vec(camera_to_world['quaternion_xyzw'])}",
        f"rpy_deg                        : {_format_vec(camera_to_world['rpy_deg'])}",
        "matrix_4x4:",
        _format_matrix(camera_to_world["matrix_4x4"]),
        "",
        "[bbox center local/world]",
        f"source                         : {center.get('source')}",
        f"bbox_center_uv                 : {_format_vec(center.get('bbox_center_uv'), 2)}",
        f"depth_center_uv                : {_format_vec(center.get('depth_center_uv'), 2)}",
        f"depth_m                        : {center.get('depth_m')}",
        f"depth_valid_count              : {center.get('depth_valid_count')}",
        f"local_camera_xyz_m             : {_format_vec(center.get('local_camera_xyz_m'))}",
        f"world_xyz_m                    : {_format_vec(center.get('world_xyz_m'))}",
    ]

    if surface is not None:
        highest = surface["highest_z_point"]
        lines.extend(
            [
                "",
                "[segmentation highest z / surface slice]",
                f"valid_mask_point_count         : {surface['valid_mask_point_count']}",
                f"surface_slice_point_count      : {surface['surface_slice_point_count']}",
                f"slice_tolerance_m              : {surface['slice_tolerance_m']}",
                f"highest_z_pixel_uv             : {_format_vec(highest['pixel_uv'], 2)}",
                f"highest_z_local_camera_xyz_m   : {_format_vec(highest['local_camera_xyz_m'])}",
                f"highest_z_world_xyz_m          : {_format_vec(highest['world_xyz_m'])}",
                f"max_world_z_m                  : {surface['max_world_z_m']:.9f}",
                f"surface_pick_image_uv          : {_format_vec(surface['pick_image_uv'], 2)}",
                f"surface_pick_local_camera_xyz_m: {_format_vec(surface['local_camera_xyz_m'])}",
                f"surface_pick_world_xyz_m       : {_format_vec(surface['world_xyz_m'])}",
                f"xy_rule                        : {surface['xy_selection_rule']}",
            ]
        )

    if surface_size is not None:
        lines.extend(
            [
                "",
                "[surface slice size]",
                f"axis_aligned_size_xy_m        : {_format_vec(surface_size['axis_aligned_size_xy_m'])}",
                f"axis_aligned_size_xy_mm       : {_format_vec(surface_size['axis_aligned_size_xy_mm'], 3)}",
                f"axis_aligned_diagonal_xy_m    : {surface_size['axis_aligned_diagonal_xy_m']:.9f}",
                f"pca_size_xy_m                 : {_format_vec(surface_size['pca_size_xy_m'])}",
                f"pca_size_xy_mm                : {_format_vec(surface_size['pca_size_xy_mm'], 3)}",
                f"pca_major_axis_angle_deg      : {surface_size['pca_major_axis_angle_deg']:.3f}",
                f"slice_pixel_bbox_uv           : {_format_vec(surface_size['slice_pixel_bbox_uv'], 2)}",
                f"size_rule                     : {surface_size['size_rule']}",
            ]
        )

    lines.extend(
        [
            "",
            "[final estimate]",
            f"estimate_mode                  : {final['estimate_mode']}",
            f"camera_ray_convention          : {final['camera_ray_convention']}",
            "predicted_local_camera_xyz_m   : "
            f"{_format_vec(final['predicted_object_local_camera_xyz_m'])}",
            "predicted_world_xyz_m          : "
            f"{_format_vec(final['predicted_object_world_xyz_m'])}",
        ]
    )

    if xy_compare is not None:
        lines.extend(
            [
                "",
                "[xy compare]",
                f"reference_xy_m                 : {_format_vec(xy_compare['reference_xy_m'])}",
                f"predicted_xy_m                 : {_format_vec(xy_compare['predicted_xy_m'])}",
                f"delta_xy_m                     : {_format_vec(xy_compare['delta_xy_m'])}",
                f"error_xy_m                     : {xy_compare['error_xy_m']:.9f}",
                f"error_xy_mm                    : {xy_compare['error_xy_mm']:.3f}",
            ]
        )

    lines.append("=============================================")
    return "\n".join(lines)


def print_box_debug_report(live) -> None:
    """Print a detailed one-shot box debug report to stdout."""
    print(format_box_debug_report(live), flush=True)
