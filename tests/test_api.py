from fastapi.testclient import TestClient

from app.main import app
from tests.utils import encode_png, make_frame

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_analyze_frame_with_violation():
    frame = make_frame(with_person=True, with_vest=False)
    png_bytes = encode_png(frame)
    response = client.post(
        "/analyze",
        files={"file": ("frame.png", png_bytes, "image/png")},
        data={"camera_id": "cam-test-1"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["camera_id"] == "cam-test-1"
    assert "no_ppe" in body["violations"]
    assert body["alert"] is not None
    assert body["latency_ms"] >= 0


def test_analyze_frame_without_violation():
    frame = make_frame(with_person=True, with_vest=True)
    png_bytes = encode_png(frame)
    response = client.post(
        "/analyze",
        files={"file": ("frame.png", png_bytes, "image/png")},
        data={"camera_id": "cam-test-2"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["violations"] == []
    assert body["alert"] is None


def test_analyze_rejects_bad_image():
    response = client.post(
        "/analyze",
        files={"file": ("not-an-image.png", b"not an image", "image/png")},
    )
    assert response.status_code == 400


def test_stats_reflect_processed_frames():
    frame = make_frame(with_person=True, with_vest=True)
    png_bytes = encode_png(frame)
    client.post("/analyze", files={"file": ("frame.png", png_bytes, "image/png")})

    response = client.get("/stats")
    assert response.status_code == 200
    body = response.json()
    assert body["frames_processed"] >= 1
    assert body["avg_latency_ms"] >= 0


def test_websocket_receives_alert_on_violation():
    with client.websocket_connect("/ws/alerts") as websocket:
        frame = make_frame(with_person=True, with_vest=False)
        png_bytes = encode_png(frame)
        client.post(
            "/analyze",
            files={"file": ("frame.png", png_bytes, "image/png")},
            data={"camera_id": "cam-ws-1"},
        )
        message = websocket.receive_json()
        assert message["type"] == "alert"
        assert message["camera_id"] == "cam-ws-1"
        assert message["alert"] is not None
