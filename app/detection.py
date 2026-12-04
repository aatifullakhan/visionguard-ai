"""Object detection backend.

`detect_frame` is the one function the rest of the app depends on. By
default it runs a lightweight, fully-deterministic OpenCV heuristic
detector (color/contour based) rather than a real YOLOv8 model: YOLOv8 (via
ultralytics + torch) is a multi-hundred-MB GPU-oriented dependency that
won't run on a free 512MB CPU hosting tier. The heuristic detector keeps
the full pipeline -- detect -> apply safety rules -> caption -> alert --
genuinely exercised end to end without it.

Swap in real YOLOv8 by setting `VISIONGUARD_FAKE_MODE=0` and installing the
optional `ultralytics` extra; `YoloDetector` below is the integration point.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.config import settings

MIN_PERSON_AREA = 1500
MIN_VEST_AREA = 150


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x, y, w, h


def _bbox_from_contour(contour) -> tuple[int, int, int, int]:
    x, y, w, h = cv2.boundingRect(contour)
    return int(x), int(y), int(w), int(h)


def _detect_persons(frame: np.ndarray) -> list[Detection]:
    """Find large, roughly person-silhouette-shaped dark/grey blobs."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_PERSON_AREA:
            continue
        confidence = min(0.99, 0.5 + area / (frame.shape[0] * frame.shape[1]))
        detections.append(Detection("person", round(confidence, 2), _bbox_from_contour(contour)))
    return detections


def _detect_safety_vests(frame: np.ndarray) -> list[Detection]:
    """Find high-visibility orange/yellow regions (hi-vis safety vests)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([10, 110, 110])
    upper = np.array([40, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_VEST_AREA:
            continue
        confidence = min(0.99, 0.6 + area / (frame.shape[0] * frame.shape[1]))
        detections.append(
            Detection("safety_vest", round(confidence, 2), _bbox_from_contour(contour))
        )
    return detections


def heuristic_detect(frame: np.ndarray) -> list[Detection]:
    return _detect_persons(frame) + _detect_safety_vests(frame)


def yolo_detect(frame: np.ndarray) -> list[Detection]:  # pragma: no cover - optional
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is not installed; set VISIONGUARD_FAKE_MODE=1 or "
            "install the optional 'ultralytics' extra."
        ) from exc

    model = YOLO("yolov8n.pt")
    results = model(frame, verbose=False)[0]
    detections = []
    for box in results.boxes:
        label = results.names[int(box.cls[0])]
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
        detections.append(Detection(label, round(confidence, 2), (x1, y1, x2 - x1, y2 - y1)))
    return detections


def detect_frame(frame: np.ndarray) -> list[Detection]:
    if settings.fake_mode:
        return heuristic_detect(frame)
    return yolo_detect(frame)
