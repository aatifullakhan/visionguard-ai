"""Safety rule evaluation: turn raw detections into violations.

Rule implemented: every detected person must have a safety vest detection
overlapping (or close to) their bounding box. A person with no nearby vest
is flagged as a `no_ppe` violation.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.detection import Detection

PROXIMITY_MARGIN = 40


@dataclass
class Violation:
    rule: str
    detection: Detection


def _expand(bbox: tuple[int, int, int, int], margin: int) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    return x - margin, y - margin, w + 2 * margin, h + 2 * margin


def _center(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = bbox
    return x + w / 2, y + h / 2


def _point_in_box(point: tuple[float, float], box: tuple[int, int, int, int]) -> bool:
    px, py = point
    x, y, w, h = box
    return x <= px <= x + w and y <= py <= y + h


def evaluate(detections: list[Detection]) -> list[Violation]:
    people = [d for d in detections if d.label == "person"]
    vests = [d for d in detections if d.label == "safety_vest"]

    violations: list[Violation] = []
    for person in people:
        search_area = _expand(person.bbox, PROXIMITY_MARGIN)
        has_vest_nearby = any(_point_in_box(_center(vest.bbox), search_area) for vest in vests)
        if not has_vest_nearby:
            violations.append(Violation("no_ppe", person))
    return violations
