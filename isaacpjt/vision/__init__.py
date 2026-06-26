"""Vision package for future object pose and camera snapshot providers."""

from .interface import DetectedObject, VisionProvider

__all__ = [
    "DetectedObject",
    "FrameTransform",
    "NamedFramePose",
    "SegmentationDetection",
    "VisionFrameClient",
    "VisionSnapshotClient",
    "VisionSnapshotResult",
    "VisionProvider",
    "YoloeSegmentationClient",
    "pixel_to_world_on_z_plane",
    "save_segmentation_overlay",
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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
