"""Vision package for future object pose and camera snapshot providers."""

from .interface import DetectedObject, VisionProvider

__all__ = [
    "DetectedObject",
    "CameraWorldCalibration",
    "BoxCoordinateResult",
    "BboxCenterEstimate",
    "DetectionSelection",
    "FrameTransform",
    "LiveBoxCoordinateResult",
    "NamedFramePose",
    "SegmentationDetection",
    "SurfaceSliceEstimate",
    "SurfaceSliceSizeMeasurement",
    "VisionFrameClient",
    "VisionSnapshotClient",
    "VisionSnapshotResult",
    "VisionProvider",
    "YoloeSegmentationClient",
    "box_coordinate_result_to_dict",
    "box_debug_report_to_dict",
    "calibrate_camera_translation_from_reference",
    "camera_world_calibration_to_dict",
    "camera_point_to_world",
    "camera_pose_from_active_stage",
    "load_camera_pose_json",
    "detect_boxes",
    "estimate_box_world_from_current_camera",
    "estimate_box_world_from_images",
    "estimate_surface_slice_world",
    "measure_surface_slice_size_world",
    "pixel_to_world_on_z_plane",
    "format_box_debug_report",
    "print_box_debug_report",
    "save_segmentation_overlay",
    "surface_slice_size_to_dict",
    "surface_slice_to_dict",
]


def __getattr__(name: str):
    if name in {"VisionSnapshotClient", "VisionSnapshotResult"}:
        from .capture import VisionSnapshotClient, VisionSnapshotResult

        globals()["VisionSnapshotClient"] = VisionSnapshotClient
        globals()["VisionSnapshotResult"] = VisionSnapshotResult
        return globals()[name]
    if name in {
        "FrameTransform",
        "NamedFramePose",
        "VisionFrameClient",
        "pixel_to_world_on_z_plane",
    }:
        from .frames import (
            FrameTransform,
            NamedFramePose,
            VisionFrameClient,
            pixel_to_world_on_z_plane,
        )

        globals()["FrameTransform"] = FrameTransform
        globals()["NamedFramePose"] = NamedFramePose
        globals()["VisionFrameClient"] = VisionFrameClient
        globals()["pixel_to_world_on_z_plane"] = pixel_to_world_on_z_plane
        return globals()[name]
    if name in {"SegmentationDetection", "YoloeSegmentationClient", "save_segmentation_overlay"}:
        from .vlm import SegmentationDetection, YoloeSegmentationClient, save_segmentation_overlay

        globals()["SegmentationDetection"] = SegmentationDetection
        globals()["YoloeSegmentationClient"] = YoloeSegmentationClient
        globals()["save_segmentation_overlay"] = save_segmentation_overlay
        return globals()[name]
    if name in {"SurfaceSliceEstimate", "estimate_surface_slice_world", "surface_slice_to_dict"}:
        from .surface_slice_pick import (
            SurfaceSliceEstimate,
            estimate_surface_slice_world,
            surface_slice_to_dict,
        )

        globals()["SurfaceSliceEstimate"] = SurfaceSliceEstimate
        globals()["estimate_surface_slice_world"] = estimate_surface_slice_world
        globals()["surface_slice_to_dict"] = surface_slice_to_dict
        return globals()[name]
    if name in {
        "SurfaceSliceSizeMeasurement",
        "measure_surface_slice_size_world",
        "surface_slice_size_to_dict",
    }:
        from .surface_slice_size import (
            SurfaceSliceSizeMeasurement,
            measure_surface_slice_size_world,
            surface_slice_size_to_dict,
        )

        globals()["SurfaceSliceSizeMeasurement"] = SurfaceSliceSizeMeasurement
        globals()["measure_surface_slice_size_world"] = measure_surface_slice_size_world
        globals()["surface_slice_size_to_dict"] = surface_slice_size_to_dict
        return globals()[name]
    if name in {
        "box_debug_report_to_dict",
        "format_box_debug_report",
        "print_box_debug_report",
    }:
        from .box_debug_report import (
            box_debug_report_to_dict,
            format_box_debug_report,
            print_box_debug_report,
        )

        globals()["box_debug_report_to_dict"] = box_debug_report_to_dict
        globals()["format_box_debug_report"] = format_box_debug_report
        globals()["print_box_debug_report"] = print_box_debug_report
        return globals()[name]
    if name in {
        "BboxCenterEstimate",
        "BoxCoordinateResult",
        "DetectionSelection",
        "LiveBoxCoordinateResult",
        "box_coordinate_result_to_dict",
        "detect_boxes",
        "estimate_box_world_from_current_camera",
        "estimate_box_world_from_images",
        "resolve_camera_pose_world",
    }:
        from .box_coordinate_estimator import (
            BboxCenterEstimate,
            BoxCoordinateResult,
            DetectionSelection,
            LiveBoxCoordinateResult,
            box_coordinate_result_to_dict,
            detect_boxes,
            estimate_box_world_from_current_camera,
            estimate_box_world_from_images,
            resolve_camera_pose_world,
        )

        globals()["BboxCenterEstimate"] = BboxCenterEstimate
        globals()["BoxCoordinateResult"] = BoxCoordinateResult
        globals()["DetectionSelection"] = DetectionSelection
        globals()["LiveBoxCoordinateResult"] = LiveBoxCoordinateResult
        globals()["box_coordinate_result_to_dict"] = box_coordinate_result_to_dict
        globals()["detect_boxes"] = detect_boxes
        globals()["estimate_box_world_from_current_camera"] = estimate_box_world_from_current_camera
        globals()["estimate_box_world_from_images"] = estimate_box_world_from_images
        globals()["resolve_camera_pose_world"] = resolve_camera_pose_world
        return globals()[name]
    if name in {
        "CameraWorldCalibration",
        "calibrate_camera_translation_from_reference",
        "camera_world_calibration_to_dict",
        "camera_point_to_world",
    }:
        from .camera_world_calibration import (
            CameraWorldCalibration,
            calibrate_camera_translation_from_reference,
            camera_world_calibration_to_dict,
            camera_point_to_world,
        )

        globals()["CameraWorldCalibration"] = CameraWorldCalibration
        globals()[
            "calibrate_camera_translation_from_reference"
        ] = calibrate_camera_translation_from_reference
        globals()["camera_world_calibration_to_dict"] = camera_world_calibration_to_dict
        globals()["camera_point_to_world"] = camera_point_to_world
        return globals()[name]
    if name in {"camera_pose_from_active_stage", "load_camera_pose_json"}:
        from .camera_pose_world import camera_pose_from_active_stage, load_camera_pose_json

        globals()["camera_pose_from_active_stage"] = camera_pose_from_active_stage
        globals()["load_camera_pose_json"] = load_camera_pose_json
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    "resolve_camera_pose_world",
