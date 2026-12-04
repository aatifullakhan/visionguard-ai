"""Ties detection -> rules -> captioning -> stats together for one frame."""
from __future__ import annotations

import numpy as np

from app.captioning import caption_incident
from app.detection import detect_frame
from app.rules import evaluate
from app.stats import Timer, tracker


def analyze_frame(frame: np.ndarray, camera_id: str) -> dict:
    with Timer() as timer:
        detections = detect_frame(frame)
        violations = evaluate(detections)
        caption = caption_incident(frame, camera_id, violations)
    tracker.record(timer.elapsed_ms)

    return {
        "camera_id": camera_id,
        "latency_ms": round(timer.elapsed_ms, 3),
        "detections": [
            {"label": d.label, "confidence": d.confidence, "bbox": list(d.bbox)}
            for d in detections
        ],
        "violations": [v.rule for v in violations],
        "alert": (
            {"caption": caption, "violation_count": len(violations)}
            if violations
            else None
        ),
    }
