#!/usr/bin/env python3
"""YOLOE-seg based VLM/segmentation helpers."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Sequence

import cv2
import numpy as np


DEFAULT_YOLOE_SEG_MODEL = "yoloe-11s-seg.pt"


@dataclass(frozen=True)
class SegmentationDetection:
    """One segmentation result in image pixel coordinates."""

    label: str
    confidence: float
    class_id: int
    bbox_xyxy: tuple[float, float, float, float]
    mask_center_uv: tuple[float, float]
    mask_area_px: int
    polygon_xy: np.ndarray | None = None
    mask: np.ndarray | None = None


def mask_center_from_binary(mask: np.ndarray) -> tuple[float, float]:
    """Return the centroid of a binary mask as image pixel (u, v)."""
    ys, xs = np.nonzero(np.asarray(mask) > 0)
    if xs.size == 0:
        raise ValueError("mask has no foreground pixels")
    return float(np.mean(xs)), float(np.mean(ys))


def resize_mask_to_image(mask: np.ndarray, image_shape: Sequence[int]) -> np.ndarray:
    """Resize a model mask to image HxW using nearest-neighbor interpolation."""
    height, width = int(image_shape[0]), int(image_shape[1])
    mask_arr = np.asarray(mask)
    if mask_arr.shape[:2] == (height, width):
        return (mask_arr > 0.5).astype(np.uint8)
    resized = cv2.resize(mask_arr.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
    return (resized > 0.5).astype(np.uint8)


def normalize_yoloe_class_prompt(prompt: object) -> str:
    """Return a YOLOE-compatible class prompt.

    Ultralytics YOLOE currently asserts that class names do not contain literal
    spaces. Keep Korean prompts untouched and convert whitespace in English
    multi-word prompts such as "teddy bear" to "teddy_bear".
    """
    return re.sub(r"\s+", "_", str(prompt).strip())


class YoloeSegmentationClient:
    """Thin wrapper around Ultralytics YOLOE segmentation."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_YOLOE_SEG_MODEL,
        classes: Sequence[str] | None = None,
        device: str | None = None,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.7,
        max_det: int = 10,
    ) -> None:
        self.model_path = str(model_path)
        self.classes = [
            normalize_yoloe_class_prompt(item)
            for item in (classes or [])
            if str(item).strip()
        ]
        self.device = device
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.max_det = int(max_det)
        self._model = None

    def detect(self, image_rgb: np.ndarray) -> list[SegmentationDetection]:
        model = self._load_model()
        if self.classes:
            model.set_classes(self.classes)

        predict_kwargs = {
            "source": np.asarray(image_rgb),
            "imgsz": self.imgsz,
            "conf": self.conf,
            "iou": self.iou,
            "max_det": self.max_det,
            "verbose": False,
            "stream": False,
        }
        if self.device:
            predict_kwargs["device"] = self.device

        results = model.predict(**predict_kwargs)
        if not results:
            return []
        return self._detections_from_result(results[0], image_rgb.shape)

    def _load_model(self):
        if self._model is None:
            os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
            from ultralytics import YOLOE

            self._model = YOLOE(self.model_path, task="segment", verbose=False)
        return self._model

    def _detections_from_result(self, result, image_shape: Sequence[int]) -> list[SegmentationDetection]:
        boxes = getattr(result, "boxes", None)
        masks = getattr(result, "masks", None)
        if boxes is None or masks is None or masks.data is None:
            return []

        names = getattr(result, "names", {}) or {}
        boxes_xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
        confidences = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
        class_ids = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)
        mask_data = masks.data.cpu().numpy() if hasattr(masks.data, "cpu") else np.asarray(masks.data)
        polygons = getattr(masks, "xy", None)

        detections: list[SegmentationDetection] = []
        for idx, raw_mask in enumerate(mask_data):
            mask = resize_mask_to_image(raw_mask, image_shape)
            try:
                center_uv = mask_center_from_binary(mask)
            except ValueError:
                continue

            class_id = int(class_ids[idx]) if idx < len(class_ids) else -1
            label = str(names.get(class_id, class_id))
            polygon = None
            if polygons is not None and idx < len(polygons):
                polygon = np.asarray(polygons[idx], dtype=np.float32)

            detections.append(
                SegmentationDetection(
                    label=label,
                    confidence=float(confidences[idx]) if idx < len(confidences) else 0.0,
                    class_id=class_id,
                    bbox_xyxy=tuple(float(value) for value in boxes_xyxy[idx][:4]),
                    mask_center_uv=center_uv,
                    mask_area_px=int(np.count_nonzero(mask)),
                    polygon_xy=polygon,
                    mask=mask,
                )
            )

        detections.sort(key=lambda det: det.confidence, reverse=True)
        return detections


def save_segmentation_overlay(
    image_rgb: np.ndarray,
    detections: Sequence[SegmentationDetection],
    output_path: str | Path,
    alpha: float = 0.35,
) -> Path:
    """Save an RGB debug image with segmentation masks, boxes, and centers."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    canvas = np.asarray(image_rgb).copy()
    if canvas.ndim != 3 or canvas.shape[2] < 3:
        raise ValueError("image_rgb must be an HxWx3 RGB image")
    canvas = canvas[:, :, :3]

    colors = [
        (255, 80, 80),
        (80, 220, 120),
        (80, 160, 255),
        (255, 210, 80),
        (220, 80, 255),
    ]
    overlay = canvas.copy()
    for idx, det in enumerate(detections):
        color = np.asarray(colors[idx % len(colors)], dtype=np.uint8)
        if det.mask is not None:
            mask = np.asarray(det.mask) > 0
            overlay[mask] = color

    canvas = cv2.addWeighted(overlay, float(alpha), canvas, 1.0 - float(alpha), 0.0)
    for idx, det in enumerate(detections):
        color = colors[idx % len(colors)]
        x1, y1, x2, y2 = [int(round(value)) for value in det.bbox_xyxy]
        u, v = [int(round(value)) for value in det.mask_center_uv]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.circle(canvas, (u, v), 5, color, -1)
        label = f"{det.label} {det.confidence:.2f}"
        text_org = (max(0, x1), max(16, y1 - 6))
        cv2.putText(
            canvas,
            label,
            text_org,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(output), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return output
