"""
core/nav_utils.py — Pure navigation helpers (no side-effects).
"""

import logging
from typing import Dict, List, Optional

import numpy as np

from core.config import CFG, VALID_DIRECTIONS, DANGER_PREFIXES, MODE_SETTINGS
from core.state  import get_mode

log = logging.getLogger("TK.nav")


def normalize_depth(raw: np.ndarray) -> np.ndarray:
    lo, hi = raw.min(), raw.max()
    if hi - lo < 1e-6:
        return np.zeros_like(raw, dtype=np.float32)
    return ((raw - lo) / (hi - lo)).astype(np.float32)


def direction_label(cx: int, frame_w: int) -> str:
    if cx < frame_w * 0.33:
        return "left"
    if cx < frame_w * 0.66:
        return "center"
    return "right"


def depth_to_risk(dv: float):
    """Map a normalized depth value (0–1) to (risk_score, label)."""
    if   dv > 0.82: return 5, "very close"
    elif dv > 0.65: return 4, "close"
    elif dv > 0.45: return 2, "nearby"
    return 1, "far"


def decide_navigation(zone_risk: dict,
                      detections: Optional[List[dict]] = None) -> str:
    l = zone_risk.get("left",   0)
    c = zone_risk.get("center", 0)
    r = zone_risk.get("right",  0)

    if max(l, c, r) == 0:
        return "Path is clear — you may proceed."

    # Center is safe despite side objects?
    if c <= CFG.safe_zone and detections:
        side_risky = [
            d for d in detections
            if d.get("total_risk", 0) >= CFG.risk_nearby
            and d.get("direction") != "center"
        ]
        if side_risky and all(
            d.get("movement") in ("static", "moving away") for d in side_risky
        ):
            return "Path is clear — you may proceed."

    if c <= CFG.safe_zone:
        return "Go straight ahead."
    if l <= r and l <= CFG.safe_zone:
        return "Move slightly left."
    if r <= l and r <= CFG.safe_zone:
        return "Move slightly right."
    if l < c and l < r:
        return "Caution — shift to your left."
    if r < c and r < l:
        return "Caution — shift to your right."
    return "Stop. The path is blocked in all directions."


def build_alert_message(label: str, direction: str, total_risk: int) -> Optional[str]:
    """Build a spoken alert; returns None if direction is invalid."""
    direction = (direction or "").strip()
    if direction not in VALID_DIRECTIONS:
        log.warning(f"[Alert] Suppressed invalid dir: label={label!r} dir={direction!r}")
        return None
    label = label.rstrip(".")
    if total_risk >= CFG.risk_danger:
        return f"Danger! {label} very close on your {direction}."
    if total_risk >= CFG.risk_warning:
        return f"Warning — {label} approaching from your {direction}."
    if total_risk >= CFG.risk_nearby:
        return f"{label} nearby on your {direction}."
    return None


def truncate_for_mode(text: str) -> str:
    """In Travel mode, limit non-danger messages to tts_max_words words."""
    max_words = MODE_SETTINGS[get_mode()]["tts_max_words"]
    if max_words is None:
        return text
    low = text.lower().strip()
    if any(low.startswith(p) for p in DANGER_PREFIXES):
        return text
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words]) + "."


def mode_setting(key: str):
    return MODE_SETTINGS[get_mode()][key]


def safe_box_id(box) -> Optional[int]:
    """Safe access to ultralytics box.id — raises in tracker-disabled states."""
    try:
        bid = box.id
        if bid is None:
            return None
        val = bid[0] if hasattr(bid, "__len__") else bid
        return int(val)
    except Exception:
        return None


def build_scene_desc(zone_risk: dict, detections: list,
                     navigation: str, face_results: list = None) -> str:
    lines = [
        f"Navigation: {navigation}",
        f"Zone risk — L:{zone_risk['left']} C:{zone_risk['center']} R:{zone_risk['right']}",
    ]
    for d in (detections or []):
        lines.append(
            f"  {d['label']} | {d['direction']} | "
            f"{d['depth_label']} | {d['movement']} | risk:{d['total_risk']}"
        )
    if not detections:
        lines.append("  No obstacles detected.")
    for fd in (face_results or []):
        lines.append(f"  Face: {fd['name']} ({'known' if fd['known'] else 'unknown'})")
    return "\n".join(lines)
