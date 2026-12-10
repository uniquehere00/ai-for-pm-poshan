"""Deterministic mock detections for UI preview (S6) and offline tests (S9)."""

from __future__ import annotations

# Mock sample detections aligned with the 18-item Kolkata menu taxonomy.
MOCK_DETECTIONS: list[dict[str, object]] = [
    {
        "label": "Pulao",
        "box_2d": [190, 475, 920, 695],
    },
    {
        "label": "Sweets or Payesh",
        "box_2d": [275, 255, 835, 500],
    },
    {
        "label": "Mixed Seasonal Vegetable Curry",
        "box_2d": [110, 385, 390, 580],
    },
    {
        "label": "Soyabean Curry",
        "box_2d": [650, 395, 990, 585],
    },
]
