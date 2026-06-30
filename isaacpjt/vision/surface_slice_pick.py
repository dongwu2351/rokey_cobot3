#!/usr/bin/env python3
"""Surface-slice world coordinate estimation from a segmentation mask."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from .frames import FrameTransform, scale_camera_matrix_to_image


@dataclass(frozen=True)
class SurfaceSliceEstimate:
    """Top surface estimate from all valid masked RGB-D pixels."""

    pick_camera_xyz_m: np.ndarray
    pick_world_xyz_m: np.ndarray
    pick_image_uv: tuple[float, float]
    max_world_z_pixel_uv: tuple[float, float]
    max_world_z_camera_xyz_m: np.ndarray
    max_world_z_world_xyz_m: np.ndarray
    top_world_z_m: float
    max_world_z_m: float
    slice_tolerance_m: float
    surface_slice_point_count: int
    valid_mask_point_count: int
    slice_center_method: str


def _mask_to_depth_shape(mask: np.ndarray, depth_shape: Sequence[int]) -> np.ndarray:
    depth_height, depth_width = int(depth_shape[0]), int(depth_shape[1])
    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 3:
        mask_arr = mask_arr[:, :, 0]
    if mask_arr.shape[:2] != (depth_height, depth_width):
        mask_arr = cv2.resize(
            mask_arr.astype(np.float32),
            (depth_width, depth_height),
            interpolation=cv2.INTER_NEAREST,
        )
    return np.asarray(mask_arr > 0, dtype=bool)


def _camera_points_from_pixels(
    u: np.ndarray,
    v: np.ndarray,
    depth_values_m: np.ndarray,
    camera_info,
    image_width: int,
    image_height: int,
    camera_ray_convention: str,
) -> np.ndarray:
    fx, fy, cx, cy = scale_camera_matrix_to_image(
        camera_info,
        image_width=int(image_width),
        image_height=int(image_height),
    )
    if abs(fx) < 1e-12 or abs(fy) < 1e-12:
        raise RuntimeError("camera_info has invalid focal length")

    z = np.asarray(depth_values_m, dtype=np.float64)
    x_norm = (np.asarray(u, dtype=np.float64) - cx) / fx
    y_norm = (np.asarray(v, dtype=np.float64) - fy * 0.0 - cy) / fy
    convention = str(camera_ray_convention or "ros-optical").strip().lower()

    if convention in ("ros", "ros-optical", "opencv"):
        return np.column_stack((x_norm * z, y_norm * z, z))
    if convention in ("isaac", "isaac-usd", "usd"):
        return np.column_stack((x_norm * z, -y_norm * z, -z))
    if convention in (
        "isaac-y-forward",
        "isaac-camera",
        "camera-y-forward",
        "y-forward",
    ):
        return np.column_stack((x_norm * z, z, y_norm * z))

    raise ValueError(
        "Unsupported camera_ray_convention="
        f"{camera_ray_convention!r}; use 'ros-optical', 'isaac-usd', "
        "or 'isaac-y-forward'."
    )


def estimate_surface_slice_world(
    image_rgb: np.ndarray,
    depth_m: np.ndarray,
    mask: np.ndarray,
    camera_info,
    camera_pose_world: FrameTransform,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
    slice_tolerance_m: float = 0.002,
    camera_ray_convention: str = "isaac-y-forward",
) -> SurfaceSliceEstimate:
    """Return [mean slice x, mean slice y, max slice z] in world coordinates."""
    image_arr = np.asarray(image_rgb)
    depth_arr = np.asarray(depth_m, dtype=np.float64)
    if image_arr.ndim < 2:
        raise RuntimeError(f"image_rgb must be at least HxW; got shape={image_arr.shape}")
    if depth_arr.ndim == 3:
        depth_arr = depth_arr[:, :, 0]
    if depth_arr.ndim != 2:
        raise RuntimeError(f"depth_m must be HxW; got shape={depth_arr.shape}")

    depth_height, depth_width = depth_arr.shape[:2]
    mask_depth = _mask_to_depth_shape(mask, depth_arr.shape)
    valid_mask = (
        mask_depth
        & np.isfinite(depth_arr)
        & (depth_arr >= float(min_depth_m))
        & (depth_arr <= float(max_depth_m))
    )
    valid_count = int(np.count_nonzero(valid_mask))
    if valid_count <= 0:
        raise RuntimeError("segmentation mask has no valid depth pixels")

    ys, xs = np.nonzero(valid_mask)
    depth_values = depth_arr[ys, xs]
    camera_points = _camera_points_from_pixels(
        u=xs,
        v=ys,
        depth_values_m=depth_values,
        camera_info=camera_info,
        image_width=depth_width,
        image_height=depth_height,
        camera_ray_convention=camera_ray_convention,
    )

    rotation = camera_pose_world.rotation_matrix
    translation = np.asarray(camera_pose_world.translation_m, dtype=np.float64).reshape(3)
    world_points = camera_points @ rotation.T + translation
    world_z = world_points[:, 2]
    max_world_z_index = int(np.argmax(world_z))
    max_world_z = float(np.max(world_z))
    tolerance = max(0.0, float(slice_tolerance_m))
    slice_mask = world_z >= max_world_z - tolerance
    slice_count = int(np.count_nonzero(slice_mask))
    if slice_count <= 0:
        raise RuntimeError("surface slice is empty after top-z filtering")

    slice_world = world_points[slice_mask]
    mean_xy = np.mean(slice_world[:, :2], axis=0)
    pick_world = np.array([float(mean_xy[0]), float(mean_xy[1]), max_world_z], dtype=np.float64)
    pick_camera = camera_pose_world.inverse_transform_point(pick_world)

    slice_xs = xs[slice_mask].astype(np.float64)
    slice_ys = ys[slice_mask].astype(np.float64)
    rgb_height, rgb_width = image_arr.shape[:2]
    pick_u = float(np.mean(slice_xs) * float(rgb_width) / float(depth_width))
    pick_v = float(np.mean(slice_ys) * float(rgb_height) / float(depth_height))
    max_u = float(xs[max_world_z_index] * float(rgb_width) / float(depth_width))
    max_v = float(ys[max_world_z_index] * float(rgb_height) / float(depth_height))

    return SurfaceSliceEstimate(
        pick_camera_xyz_m=pick_camera,
        pick_world_xyz_m=pick_world,
        pick_image_uv=(pick_u, pick_v),
        max_world_z_pixel_uv=(max_u, max_v),
        max_world_z_camera_xyz_m=camera_points[max_world_z_index],
        max_world_z_world_xyz_m=world_points[max_world_z_index],
        top_world_z_m=max_world_z,
        max_world_z_m=max_world_z,
        slice_tolerance_m=tolerance,
        surface_slice_point_count=slice_count,
        valid_mask_point_count=valid_count,
        slice_center_method="mean",
    )


def array_to_list(values: Sequence[float] | np.ndarray | None) -> list[float] | None:
    if values is None:
        return None
    return [float(value) for value in np.asarray(values, dtype=np.float64).reshape(-1)]


def surface_slice_to_dict(estimate: SurfaceSliceEstimate) -> dict[str, object]:
    """Return a JSON-friendly representation of a surface-slice estimate."""
    return {
        "pick_camera_xyz_m": array_to_list(estimate.pick_camera_xyz_m),
        "pick_world_xyz_m": array_to_list(estimate.pick_world_xyz_m),
        "pick_image_uv": [float(value) for value in estimate.pick_image_uv],
        "max_world_z_pixel_uv": [float(value) for value in estimate.max_world_z_pixel_uv],
        "max_world_z_camera_xyz_m": array_to_list(estimate.max_world_z_camera_xyz_m),
        "max_world_z_world_xyz_m": array_to_list(estimate.max_world_z_world_xyz_m),
        "top_world_z_m": float(estimate.top_world_z_m),
        "max_world_z_m": float(estimate.max_world_z_m),
        "slice_tolerance_m": float(estimate.slice_tolerance_m),
        "surface_slice_point_count": int(estimate.surface_slice_point_count),
        "valid_mask_point_count": int(estimate.valid_mask_point_count),
        "slice_center_method": estimate.slice_center_method,
    }
