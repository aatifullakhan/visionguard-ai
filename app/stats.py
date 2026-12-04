"""Rolling performance stats for the detection pipeline.

Tracks real per-frame processing latency (not a hard-coded number) so
`/stats` reports genuine throughput/latency for whatever hardware the
service is actually running on.
"""
from __future__ import annotations

import time
from collections import deque


class PerformanceTracker:
    def __init__(self, window: int = 200) -> None:
        self._latencies_ms: deque[float] = deque(maxlen=window)
        self._frames_processed = 0

    def record(self, latency_ms: float) -> None:
        self._latencies_ms.append(latency_ms)
        self._frames_processed += 1

    def snapshot(self, latency_budget_ms: float) -> dict:
        if not self._latencies_ms:
            return {
                "frames_processed": 0,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "estimated_fps": 0.0,
                "within_latency_budget": True,
            }
        latencies = sorted(self._latencies_ms)
        avg = sum(latencies) / len(latencies)
        p95 = latencies[int(0.95 * (len(latencies) - 1))]
        fps = 1000.0 / avg if avg > 0 else 0.0
        return {
            "frames_processed": self._frames_processed,
            "avg_latency_ms": round(avg, 3),
            "p95_latency_ms": round(p95, 3),
            "estimated_fps": round(fps, 1),
            "within_latency_budget": p95 <= latency_budget_ms,
        }


class Timer:
    """Context manager returning elapsed wall time in milliseconds."""

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_exc) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000


tracker = PerformanceTracker()
