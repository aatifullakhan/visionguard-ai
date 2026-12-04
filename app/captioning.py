"""Incident captioning for a detected safety violation.

In fake mode (the default) this produces a clear, deterministic caption
from the violation's own data -- no network call, no API key. When
`OPENAI_API_KEY` is set, `caption_with_gpt4_vision` sends the actual frame
to a GPT-4 Vision-capable model for a real automatic caption.
"""
from __future__ import annotations

import base64
import os

import cv2
import numpy as np

from app.rules import Violation

_RULE_DESCRIPTIONS = {
    "no_ppe": "person without a visible safety vest",
}


def fake_caption(camera_id: str, violations: list[Violation]) -> str:
    if not violations:
        return ""
    descriptions = [
        _RULE_DESCRIPTIONS.get(v.rule, v.rule) for v in violations
    ]
    unique = sorted(set(descriptions))
    return (
        f"Camera '{camera_id}': detected {len(violations)} safety violation(s) "
        f"-- {', '.join(unique)}."
    )


def caption_with_gpt4_vision(frame: np.ndarray, camera_id: str) -> str:  # pragma: no cover - optional
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("Failed to encode frame for captioning.")
    image_b64 = base64.b64encode(buffer).decode("utf-8")

    response = client.chat.completions.create(
        model=os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"),
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"This frame is from safety camera '{camera_id}'. "
                            "Describe any workplace safety violation visible "
                            "(e.g. missing PPE) in one short sentence."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                ],
            }
        ],
        max_tokens=60,
    )
    return response.choices[0].message.content or ""


def caption_incident(frame: np.ndarray, camera_id: str, violations: list[Violation]) -> str:
    if not violations:
        return ""
    if os.getenv("OPENAI_API_KEY"):
        try:
            return caption_with_gpt4_vision(frame, camera_id)
        except Exception:
            # Never let a captioning failure take down the alert pipeline --
            # fall back to the deterministic caption instead.
            return fake_caption(camera_id, violations)
    return fake_caption(camera_id, violations)
