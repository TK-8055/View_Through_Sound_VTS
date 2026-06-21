"""
core/state.py — Shared mutable state and threading primitives.

All modules import from here; nothing imports from navigation/voice/tts
directly to avoid circular deps.
"""

import queue
import threading
from typing import Dict, List


# ── Lifecycle ─────────────────────────────────────────────────────────────────
shutdown_flag   = threading.Event()
command_active  = threading.Event()
safe_scan_running = threading.Event()

# ── TTS ───────────────────────────────────────────────────────────────────────
tts_queue        = queue.Queue()
tts_speaking     = threading.Event()
tts_last_clear   = 0.0
tts_time_lock    = threading.Lock()
tts_worker_ready = threading.Event()

# ── Current mode ──────────────────────────────────────────────────────────────
from core.config import Mode
_current_mode = Mode.TRAVEL
_mode_lock    = threading.Lock()


def get_mode() -> str:
    with _mode_lock:
        return _current_mode


def set_mode_raw(new_mode: str):
    global _current_mode
    with _mode_lock:
        _current_mode = new_mode


# ── Scene state (written by nav loop, read by voice/action handlers) ──────────
scene_state: Dict = {
    "zone_risk":    {"left": 0, "center": 0, "right": 0},
    "detections":   [],
    "navigation":   "unknown",
    "face_results": [],
    "lock":         threading.Lock(),
}

# ── Face capture handshake ────────────────────────────────────────────────────
face_capture_request: Dict = {
    "active":  False,
    "name":    "",
    "done":    threading.Event(),
    "success": False,
    "lock":    threading.Lock(),
}

# ── Conversation history ──────────────────────────────────────────────────────
_conv_history: List[Dict] = []
_conv_lock    = threading.Lock()


def conv_add(role: str, content: str):
    from core.config import CFG
    with _conv_lock:
        _conv_history.append({"role": role, "content": content})
        max_entries = CFG.conv_history_turns * 2
        if len(_conv_history) > max_entries:
            del _conv_history[:-max_entries]


def conv_get() -> List[Dict]:
    with _conv_lock:
        return list(_conv_history)


# ── YOLO reference (set by nav loop, read by action router) ──────────────────
yolo_ref: List = [None]
