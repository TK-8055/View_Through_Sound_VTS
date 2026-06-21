"""
core/memory.py — Speech cooldown memory, object alert de-duplication,
                  person appearance tracker, and response cache.
"""

import logging
import os
import time
import threading
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.config import CFG, VALID_DIRECTIONS

log = logging.getLogger("TK.memory")

SNAPSHOT_DIR = os.path.join(CFG.faces_dir, "snapshots")
os.makedirs(SNAPSHOT_DIR, exist_ok=True)


# ── Speech cooldown ───────────────────────────────────────────────────────────
class SpeechMemory:
    _COOLDOWNS = {
        "danger":  6,
        "alert":  20,
        "nav":    25,
        "face":   45,
        "general": 10,
    }

    def __init__(self):
        self._lock      = threading.Lock()
        self._cat_time: Dict[str, float] = {}
        self._last_any  = 0.0
        self._last_nav  = ""
        self._last_nav_t = 0.0

    @staticmethod
    def _category(msg: str, danger: bool) -> str:
        if danger: return "danger"
        m = msg.lower()
        if m.startswith("danger"): return "danger"
        if m.startswith("warning") or "nearby" in m or "approaching" in m: return "alert"
        if any(k in m for k in ["go straight","move slightly","shift to",
                                  "path is clear","caution","stop. the"]): return "nav"
        if any(k in m for k in ["unknown person","is ahead","someone is",
                                  "on your left","on your right"]): return "face"
        return "general"

    def should_speak(self, message: str, danger: bool = False) -> bool:
        now = time.time()
        with self._lock:
            if now - self._last_any < CFG.cooldown_sec:
                return False
            cat = self._category(message, danger)
            return (now - self._cat_time.get(cat, 0.0)) >= self._COOLDOWNS[cat]

    def record(self, message: str, danger: bool = False):
        now = time.time()
        with self._lock:
            self._cat_time[self._category(message, danger)] = now
            self._last_any = now

    def nav_changed(self, new_nav: str) -> bool:
        now = time.time()
        with self._lock:
            changed    = new_nav != self._last_nav
            old_enough = (now - self._last_nav_t) >= CFG.nav_repeat_min_sec
            if changed:
                self._last_nav = new_nav
            if changed and old_enough:
                self._last_nav_t = now
                return True
            return False


speech_memory = SpeechMemory()


# ── Object alert de-dup ───────────────────────────────────────────────────────
class ObjectAlertMemory:
    def __init__(self, forget_sec: float = 6.0):
        self._forget = forget_sec
        self._lock   = threading.Lock()
        self._seen:  Dict[Tuple[str, str], float] = {}
        self._warned: Dict[Tuple[str, str], bool]  = {}

    def should_warn(self, label: str, direction: str) -> bool:
        if direction not in VALID_DIRECTIONS:
            return False
        key = (label, direction)
        now = time.time()
        with self._lock:
            if now - self._seen.get(key, 0.0) > self._forget:
                self._warned[key] = False
            return not self._warned.get(key, False)

    def mark_warned(self, label: str, direction: str):
        if direction not in VALID_DIRECTIONS:
            return
        key = (label, direction)
        with self._lock:
            self._warned[key] = True
            self._seen[key]   = time.time()

    def refresh(self, label: str, direction: str):
        if direction not in VALID_DIRECTIONS:
            return
        with self._lock:
            self._seen[(label, direction)] = time.time()


object_alert_memory = ObjectAlertMemory(forget_sec=CFG.object_forget_sec)


# ── Person tracker ────────────────────────────────────────────────────────────
class PersonTracker:
    _BUCKET_PX = 60

    def __init__(self):
        self._lock   = threading.Lock()
        self._slots: Dict[int, dict] = {}
        self._announced: Dict[str, float] = {}
        self._snap_count = 0

    def _bucket(self, bbox) -> int:
        x1, _, x2, _ = bbox
        return (x1 + x2) // 2 // self._BUCKET_PX

    @staticmethod
    def _canon(name: str) -> str:
        n = name.strip().lower()
        return "unknown" if n in ("", "person", "unknown", "unknown person") else n

    def _can_announce(self, canon: str) -> bool:
        now = time.time()
        if now - self._announced.get(canon, 0.0) >= CFG.person_reannounce_sec:
            self._announced[canon] = now
            return True
        return False

    def update(self, face_results: list, frame: np.ndarray) -> List[str]:
        from core.nav_utils import direction_label
        from core.tts import is_safe

        now    = time.time()
        events = []
        seen   = set()

        with self._lock:
            for fd in face_results:
                bkt   = self._bucket(fd["bbox"])
                raw   = fd["name"] if fd.get("known") else "unknown person"
                canon = self._canon(raw)
                seen.add(bkt)
                slot  = self._slots.get(bkt)

                if slot is None:
                    self._slots[bkt] = {"name": canon, "last_seen": now}
                    if self._can_announce(canon):
                        msg = self._make_speech(fd["bbox"], canon)
                        if is_safe(msg):
                            events.append(msg)
                        self._save_snapshot(fd["bbox"], frame, canon)
                else:
                    slot["last_seen"] = now
                    if slot["name"] == "unknown" and canon != "unknown":
                        slot["name"] = canon
                        if self._can_announce(canon):
                            msg = f"That's {raw}."
                            if is_safe(msg):
                                events.append(msg)
                            self._save_snapshot(fd["bbox"], frame, canon)

            stale = [b for b, s in self._slots.items()
                     if b not in seen and
                     now - s["last_seen"] > CFG.person_disappear_sec]
            for b in stale:
                del self._slots[b]

        return events

    def _make_speech(self, bbox, canon: str) -> str:
        from core.nav_utils import direction_label
        x1, _, x2, _ = bbox
        pos = direction_label((x1 + x2) // 2, CFG.frame_w)
        loc = {"left": "on your left", "center": "ahead", "right": "on your right"}.get(pos, "ahead")
        return f"Someone is {loc}." if canon == "unknown" else f"{canon.title()} is {loc}."

    def _save_snapshot(self, bbox, frame: np.ndarray, canon: str):
        try:
            x1, y1, x2, y2 = bbox
            pad = 10
            h, w = frame.shape[:2]
            crop = frame[max(0, y1-pad):min(h, y2+pad),
                         max(0, x1-pad):min(w, x2+pad)]
            if crop.size == 0:
                return
            self._snap_count += 1
            path = os.path.join(SNAPSHOT_DIR,
                                 f"{canon}_{int(time.time())}_{self._snap_count:04d}.jpg")
            cv2.imwrite(path, crop)
        except Exception as e:
            log.warning(f"[Tracker] Snapshot failed: {e}")


person_tracker = PersonTracker()


# ── LLM response cache ────────────────────────────────────────────────────────
_cache: Dict[str, Tuple[float, str]] = {}
_cache_lock = threading.Lock()


def cache_get(key: str) -> Optional[str]:
    with _cache_lock:
        entry = _cache.get(key)
    if entry and (time.time() - entry[0]) < CFG.response_cache_ttl:
        return entry[1]
    return None


def cache_set(key: str, value: str):
    with _cache_lock:
        _cache[key] = (time.time(), value)


def cache_clear():
    with _cache_lock:
        _cache.clear()
