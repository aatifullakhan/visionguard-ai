from __future__ import annotations

import cv2
import numpy as np


def make_frame(with_person: bool = False, with_vest: bool = False) -> np.ndarray:
    """Build a synthetic BGR frame for testing the detection heuristics.

    A "person" is a large dark-grey rectangle (the heuristic detector looks
    for large dark blobs). A "safety vest" is a smaller orange rectangle
    overlapping the person (the heuristic detector looks for hi-vis
    orange/yellow regions).
    """
    frame = np.full((300, 300, 3), 255, dtype=np.uint8)  # white background

    if with_person:
        cv2.rectangle(frame, (80, 60), (200, 260), (80, 80, 80), thickness=-1)
    if with_vest:
        # Orange (BGR) patch positioned over the person's torso.
        cv2.rectangle(frame, (110, 100), (170, 150), (0, 140, 255), thickness=-1)

    return frame


def encode_png(frame: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", frame)
    assert ok
    return buffer.tobytes()
