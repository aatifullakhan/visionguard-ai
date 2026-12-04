from app.detection import Detection
from app.rules import evaluate


def test_person_without_vest_is_a_violation():
    detections = [Detection("person", 0.9, (0, 0, 100, 200))]
    violations = evaluate(detections)
    assert len(violations) == 1
    assert violations[0].rule == "no_ppe"


def test_person_with_nearby_vest_is_not_a_violation():
    detections = [
        Detection("person", 0.9, (0, 0, 100, 200)),
        Detection("safety_vest", 0.8, (20, 50, 40, 40)),
    ]
    assert evaluate(detections) == []


def test_person_with_distant_vest_is_still_a_violation():
    detections = [
        Detection("person", 0.9, (0, 0, 100, 200)),
        Detection("safety_vest", 0.8, (900, 900, 20, 20)),
    ]
    violations = evaluate(detections)
    assert len(violations) == 1


def test_no_people_means_no_violations():
    detections = [Detection("safety_vest", 0.8, (20, 50, 40, 40))]
    assert evaluate(detections) == []


def test_multiple_people_each_evaluated():
    detections = [
        Detection("person", 0.9, (0, 0, 100, 200)),
        Detection("person", 0.9, (500, 500, 100, 200)),
        Detection("safety_vest", 0.8, (20, 50, 40, 40)),
    ]
    violations = evaluate(detections)
    assert len(violations) == 1  # only the second person lacks a nearby vest
