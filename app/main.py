"""FastAPI backend for VisionGuard AI.

Accepts a video frame, runs it through the detection -> safety-rule ->
captioning pipeline, broadcasts any resulting alert over WebSocket in real
time, and tracks rolling latency/throughput stats.
"""
from __future__ import annotations

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.events import alert_bus
from app.pipeline import analyze_frame
from app.stats import tracker

app = FastAPI(
    title="VisionGuard AI",
    version="0.1.0",
    description=(
        "Real-time computer vision safety platform: detects safety "
        "violations from video frames and raises alerts with automatic "
        "incident captioning."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "fake_mode": settings.fake_mode}


@app.get("/stats")
def stats() -> dict:
    return tracker.snapshot(settings.latency_budget_ms)


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    camera_id: str = Form("camera-1"),
) -> dict:
    raw = await file.read()
    buffer = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    result = analyze_frame(frame, camera_id)
    if result["alert"]:
        await alert_bus.broadcast({"type": "alert", **result})
    return result


@app.websocket("/ws/alerts")
async def ws_alerts(websocket: WebSocket) -> None:
    await alert_bus.connect(websocket)
    try:
        while True:
            # Clients don't need to send anything; this just keeps the
            # connection open and lets us detect disconnects promptly.
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        await alert_bus.disconnect(websocket)
