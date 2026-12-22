"""Worlds 2026 in-game HUD telemetry extraction package."""

from .layout import (
    BASE_H,
    BASE_W,
    HUD_MODE_REPLAY,
    HUD_MODE_STANDARD,
    HUD_MODE_TEAMFIGHT,
    HUD_MODE_UNKNOWN,
    classify_hud_mode,
    detect_minimap_rect,
)

__all__ = [
    "BASE_W",
    "BASE_H",
    "HUD_MODE_STANDARD",
    "HUD_MODE_TEAMFIGHT",
    "HUD_MODE_REPLAY",
    "HUD_MODE_UNKNOWN",
    "classify_hud_mode",
    "detect_minimap_rect",
]
