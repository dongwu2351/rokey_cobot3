#!/usr/bin/env python3
"""Measure object size from the top surface slice of a segmentation mask."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .frames import FrameTransform
from .surface_slice_pick import (
    _camera_points_from_pixels,
    _mask_to_depth_shape,
    array_to_list,
)


@dataclass(frozen=True)
class SurfaceSliceSizeMeasurement:
    """Object size estimate from points within a tolerance of the top z value."""

    max_world_z_m: float
    slice_tolerance_m: float
    valid_mask_point_count: int
    surface_slice_point_count: int
    max_world_z_pixel_uv: tuple[float, float]
    max_world_z_camera_xyz_m: np.ndarray
    max_world_z_world_xyz_m: np.ndarray
    centroid_world_xyz_m: np.ndarray
    centroid_camera_xyz_m: np.ndarray
    centroid_image_uv: tuple[float, float]
    axis_aligned_min_world_xyz_m: np.ndarray
    axis_aligned_max_world_xyz_m: np.ndarray
    axis_aligned_size_xyz_m: np.ndarray
    axis_aligned_size_xy_m: np.ndarray
    axis_aligned_diagonal_xy_m: float
    pca_center_world_xy_m: np.ndarray
    pca_axes_world_xy: np.ndarray
    pca_min_xy_m: np.ndarray
    pca_max_xy_m: np.ndarray
    pca_size_xy_m: np.ndarray
    pca_major_axis_angle_deg: float
    slice_pixel_bbox_uv: tuple[float, float, float, float]
    slice_pixel_size_uv: tuple[float, float]
    measurement_method: str


def _pca_measure_xy(points_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    if points_xy.shape[0] <= 1:
        center = np.mean(points_xy, axis=0) if points_xy.size else np.zeros(2, dtype=np.float64)
        axes = np.eye(2, dtype=np.float64)
        projected = (points_xy - center) @ axes
    else:
        center = np.mean(points_xy, axis=0)
        centered = points_xy - center
        covariance = centered.T @ centered / max(1, points_xy.shape[0] - 1)
        eig_values, eig_vectors = np.linalg.eigh(covariance)
        order = np.argsort(eig_values)[::-1]
        axes = eig_vectors[:, order]
        if np.linalg.det(axes) < 0.0:
            axes[:, 1] *= -1.0
        projected = centered @ axes

    min_xy = np.min(projected, axis=0) if projected.size else np.zeros(2, dtype=np.float64)
    max_xy = np.max(projected, axis=0) if projected.size else np.zeros(2, dtype=np.float64)
    size_xy = max_xy - min_xy
    major_axis = axes[:, 0]
    angle_deg = math.degrees(math.atan2(float(major_axis[1]), float(major_axis[0])))
    return center, axes, min_xy, max_xy, size_xy, angle_deg


def measure_surface_slice_size_world(
    image_rgb: np.ndarray,
    depth_m: np.ndarray,
    mask: np.ndarray,
    camera_info,
    camera_pose_world: FrameTransform,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
    slice_tolerance_m: float = 0.002,
    camera_ray_convention: str = "isaac-y-forward",
) -> SurfaceSliceSizeMeasurement:
    """Measure top-slice object size in world coordinates.

    The measurement uses the same top-surface rule as surface-slice picking:
    convert all valid masked depth pixels to world XYZ, find max world z, keep
    points within ``slice_tolerance_m`` below it, and measure that 2D XY slice.
    """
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
    max_world_z = float(world_z[max_world_z_index])
    tolerance = max(0.0, float(slice_tolerance_m))
    slice_mask = world_z >= max_world_z - tolerance
    slice_count = int(np.count_nonzero(slice_mask))
    if slice_count <= 0:
        raise RuntimeError("surface slice is empty after top-z filtering")

    slice_world = world_points[slice_mask]
    slice_camera = camera_points[slice_mask]
    slice_xs = xs[slice_mask].astype(np.float64)
    slice_ys = ys[slice_mask].astype(np.float64)
    rgb_height, rgb_width = image_arr.shape[:2]
    scale_u = float(rgb_width) / float(depth_width)
    scale_v = float(rgb_height) / float(depth_height)

    centroid_world = np.mean(slice_world, axis=0)
    centroid_camera = np.mean(slice_camera, axis=0)
    centroid_uv = (
        float(np.mean(slice_xs) * scale_u),
        float(np.mean(slice_ys) * scale_v),
    )
    min_world = np.min(slice_world, axis=0)
    max_world = np.max(slice_world, axis=0)
    size_xyz = max_world - min_world
    size_xy = size_xyz[:2]
    diagonal_xy = float(np.linalg.norm(size_xy))
    pca_center, pca_axes, pca_min, pca_max, pca_size, pca_angle = _pca_measure_xy(
        slice_world[:, :2]
    )

    min_u = float(np.min(slice_xs) * scale_u)
    max_u = float(np.max(slice_xs) * scale_u)
    min_v = float(np.min(slice_ys) * scale_v)
    max_v = float(np.max(slice_ys) * scale_v)
    max_u_px = float(xs[max_world_z_index] * scale_u)
    max_v_px = float(ys[max_world_z_index] * scale_v)

    return SurfaceSliceSizeMeasurement(
        max_world_z_m=max_world_z,
        slice_tolerance_m=tolerance,
        valid_mask_point_count=valid_count,
        surface_slice_point_count=slice_count,
        max_world_z_pixel_uv=(max_u_px, max_v_px),
        max_world_z_camera_xyz_m=camera_points[max_world_z_index],
        max_world_z_world_xyz_m=world_points[max_world_z_index],
        centroid_world_xyz_m=centroid_world,
        centroid_camera_xyz_m=centroid_camera,
        centroid_image_uv=centroid_uv,
        axis_aligned_min_world_xyz_m=min_world,
        axis_aligned_max_world_xyz_m=max_world,
        axis_aligned_size_xyz_m=size_xyz,
        axis_aligned_size_xy_m=size_xy,
        axis_aligned_diagonal_xy_m=diagonal_xy,
        pca_center_world_xy_m=pca_center,
        pca_axes_world_xy=pca_axes,
        pca_min_xy_m=pca_min,
        pca_max_xy_m=pca_max,
        pca_size_xy_m=pca_size,
        pca_major_axis_angle_deg=float(pca_angle),
        slice_pixel_bbox_uv=(min_u, min_v, max_u, max_v),
        slice_pixel_size_uv=(float(max_u - min_u), float(max_v - min_v)),
        measurement_method=(
            "top-surface world XY measurement from mask points with "
            "world_z >= max_world_z_m - slice_tolerance_m"
        ),
    )


def surface_slice_size_to_dict(estimate: SurfaceSliceSizeMeasurement) -> dict[str, object]:
    """Return a JSON-friendly size measurement."""
    return {
        "max_world_z_m": float(estimate.max_world_z_m),
        "slice_tolerance_m": float(estimate.slice_tolerance_m),
        "valid_mask_point_count": int(estimate.valid_mask_point_count),
        "surface_slice_point_count": int(estimate.surface_slice_point_count),
        "max_world_z_pixel_uv": [float(value) for value in estimate.max_world_z_pixel_uv],
        "max_world_z_camera_xyz_m": array_to_list(estimate.max_world_z_camera_xyz_m),
        "max_world_z_world_xyz_m": array_to_list(estimate.max_world_z_world_xyz_m),
        "centroid_world_xyz_m": array_to_list(estimate.centroid_world_xyz_m),
        "centroid_camera_xyz_m": array_to_list(estimate.centroid_camera_xyz_m),
        "centroid_image_uv": [float(value) for value in estimate.centroid_image_uv],
        "axis_aligned_min_world_xyz_m": array_to_list(
            estimate.axis_aligned_min_world_xyz_m
        ),
        "axis_aligned_max_world_xyz_m": array_to_list(
            estimate.axis_aligned_max_world_xyz_m
        ),
        "axis_aligned_size_xyz_m": array_to_list(estimate.axis_aligned_size_xyz_m),
        "axis_aligned_size_xy_m": array_to_list(estimate.axis_aligned_size_xy_m),
        "axis_aligned_size_xy_mm": [
            float(value) * 1000.0 for value in estimate.axis_aligned_size_xy_m
        ],
        "axis_aligned_diagonal_xy_m": float(estimate.axis_aligned_diagonal_xy_m),
        "axis_aligned_diagonal_xy_mm": float(estimate.axis_aligned_diagonal_xy_m * 1000.0),
        "pca_center_world_xy_m": array_to_list(estimate.pca_center_world_xy_m),
        "pca_axes_world_xy": np.asarray(estimate.pca_axes_world_xy, dtype=np.float64).tolist(),
        "pca_min_xy_m": array_to_list(estimate.pca_min_xy_m),
        "pca_max_xy_m": array_to_list(estimate.pca_max_xy_m),
        "pca_size_xy_m": array_to_list(estimate.pca_size_xy_m),
        "pca_size_xy_mm": [float(value) * 1000.0 for value in estimate.pca_size_xy_m],
        "pca_major_axis_angle_deg": float(estimate.pca_major_axis_angle_deg),
        "slice_pixel_bbox_uv": [float(value) for value in estimate.slice_pixel_bbox_uv],
        "slice_pixel_size_uv": [float(value) for value in estimate.slice_pixel_size_uv],
        "measurement_method": estimate.measurement_method,
    }
