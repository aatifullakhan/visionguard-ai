import os

from app.captioning import caption_incident, fake_caption
from app.detection import Detection
from app.rules import Violation
from tests.utils import make_frame


def test_fake_caption_empty_for_no_violations():
    assert fake_caption("cam-1", []) == ""


def test_fake_caption_describes_violation():
    violation = Violation("no_ppe", Detection("person", 0.9, (0, 0, 10, 10)))
    caption = fake_caption("cam-1", [violation])
    assert "cam-1" in caption
    assert "safety vest" in caption


def test_caption_incident_uses_fake_path_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    violation = Violation("no_ppe", Detection("person", 0.9, (0, 0, 10, 10)))
    frame = make_frame(with_person=True)
    caption = caption_incident(frame, "cam-2", [violation])
    assert "cam-2" in caption


def test_caption_incident_returns_empty_without_violations():
    frame = make_frame()
    assert caption_incident(frame, "cam-3", []) == ""
