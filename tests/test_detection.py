from app.detection import heuristic_detect
from tests.utils import make_frame


def test_detects_nothing_in_empty_frame():
    frame = make_frame(with_person=False, with_vest=False)
    assert heuristic_detect(frame) == []


def test_detects_person():
    frame = make_frame(with_person=True, with_vest=False)
    detections = heuristic_detect(frame)
    labels = [d.label for d in detections]
    assert "person" in labels
    assert "safety_vest" not in labels


def test_detects_person_and_vest():
    frame = make_frame(with_person=True, with_vest=True)
    detections = heuristic_detect(frame)
    labels = {d.label for d in detections}
    assert labels == {"person", "safety_vest"}


def test_confidences_are_in_valid_range():
    frame = make_frame(with_person=True, with_vest=True)
    for detection in heuristic_detect(frame):
        assert 0.0 <= detection.confidence <= 1.0
