# VisionGuard AI — Real-Time Computer Vision Safety Platform

Detects workplace safety violations (missing PPE) from camera frames and
raises real-time alerts with automatic incident captioning, over a FastAPI
+ WebSocket backend.

## Live demo

- **Frontend:** https://aatifullakhan.github.io/visionguard-ai/frontend/
- **API docs:** https://visionguard-ai-66eb.onrender.com/docs

> Hosted on Render's free tier — the backend spins down after inactivity, so
> the first request after a while can take ~50s to wake up.

## Pipeline

`POST /analyze` (upload a frame) runs:

1. **Detection** — find people and high-visibility safety vests in the frame.
2. **Safety rules** — any person with no safety vest nearby is a `no_ppe`
   violation (`app/rules.py`).
3. **Incident captioning** — a short, automatic caption describing the
   violation (`app/captioning.py`).
4. **Alerting** — if there's a violation, it's broadcast immediately to
   every client connected to `WS /ws/alerts`.
5. **Stats** — every frame's processing latency is recorded; `GET /stats`
   reports rolling average/p95 latency and estimated FPS.

## Detection backend

By default (`VISIONGUARD_FAKE_MODE=1`, the default) detection runs on a
lightweight, fully-deterministic OpenCV heuristic (color + contour
analysis: large dark blobs as people, orange/yellow regions as hi-vis
vests). **Real YOLOv8** (via the optional `ultralytics` package) is wired
in behind the same interface in `app/detection.py` — it's simply not the
default, because YOLOv8 + torch is a multi-hundred-MB, GPU-oriented
dependency that doesn't fit a free 512MB CPU hosting tier. Set
`VISIONGUARD_FAKE_MODE=0` and install `ultralytics` to use it.

## Captioning backend

By default, incident captions are generated deterministically from the
violation data (no network call). Set `OPENAI_API_KEY` to have
`app/captioning.py` send the actual frame to a GPT-4 Vision-capable model
for a real automatic caption, with an automatic fallback to the
deterministic caption if that call fails for any reason.

## Running locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://localhost:8000/docs` for the interactive API, or connect a
WebSocket client to `ws://localhost:8000/ws/alerts` to watch alerts arrive
live as frames are analyzed.

## Tests

```bash
pip install -r requirements.txt
pytest
```

## Docker

```bash
docker build -t visionguard-ai .
docker run -p 8000:8000 visionguard-ai
```
