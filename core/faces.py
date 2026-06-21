"""
core/faces.py — Face database helpers and recognition engine.

Uses face_recognition (dlib) when available; falls back to Haar cascades.
"""

import json
import logging
import os
import shutil
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.config import CFG, Mode
from core.state  import get_mode

log = logging.getLogger("TK.faces")

try:
    import face_recognition as _fr
    _FR_OK = True
except ImportError:
    _FR_OK = False
    log.info("[Faces] face_recognition not installed — Haar fallback.")

SNAPSHOT_DIR = os.path.join(CFG.faces_dir, "snapshots")
os.makedirs(SNAPSHOT_DIR, exist_ok=True)


# ── Database helpers ──────────────────────────────────────────────────────────
def db_load() -> dict:
    if os.path.exists(CFG.db_file):
        try:
            with open(CFG.db_file) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            log.error(f"[DB] Corrupted, starting fresh: {e}")
    return {}


def db_save(db: dict):
    try:
        with open(CFG.db_file, "w") as f:
            json.dump(db, f, indent=2)
    except OSError as e:
        log.error(f"[DB] Save failed: {e}")


def db_register(name: str, frames: List[np.ndarray]) -> bool:
    name = name.strip()
    if not name or not frames:
        return False
    folder = os.path.join(CFG.faces_dir, name)
    os.makedirs(folder, exist_ok=True)
    db = db_load()
    paths = []
    for i, frame in enumerate(frames):
        p = os.path.join(folder, f"{i:03d}.jpg")
        cv2.imwrite(p, frame)
        paths.append(p)
    db[name] = paths
    db_save(db)
    return True


def db_delete(name: str) -> bool:
    db  = db_load()
    key = next((k for k in db if k.lower() == name.strip().lower()), None)
    if not key:
        return False
    folder = os.path.join(CFG.faces_dir, key)
    if os.path.exists(folder):
        shutil.rmtree(folder)
    del db[key]
    db_save(db)
    return True


# ── Recognition engine ────────────────────────────────────────────────────────
class FaceEngine:
    """
    Dual-mode face recognizer:
      - face_recognition (dlib HOG) when the library is installed
      - Haar cascades as a lightweight fallback
    """

    def __init__(self):
        self._lock         = threading.Lock()
        self.encodings:    List = []
        self.names:        List[str] = []
        self.frame_count   = 0
        self.last_results: List[dict] = []

        self._haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.reload()

    # ── Public ────────────────────────────────────────────────────────────────
    def reload(self):
        """Reload all known face encodings from the database."""
        with self._lock:
            self.encodings.clear()
            self.names.clear()
            if not _FR_OK:
                return
            db = db_load()
            count = 0
            for name, paths in db.items():
                for p in paths:
                    if not os.path.exists(p):
                        continue
                    try:
                        img  = _fr.load_image_file(p)
                        encs = _fr.face_encodings(img)
                        if encs:
                            self.encodings.append(encs[0])
                            self.names.append(name)
                            count += 1
                    except Exception as e:
                        log.warning(f"[Faces] Load error {p}: {e}")
            log.info(f"[Faces] Loaded {count} encodings for {list(db.keys())}")

    def recognize(self, frame: np.ndarray) -> List[dict]:
        self.frame_count += 1
        every = MODE_FACE_EVERY.get(get_mode(), 10)
        if self.frame_count % every != 0:
            return self.last_results

        results = (
            self._recog_fr(frame)
            if _FR_OK and self.encodings
            else self._recog_haar(frame)
        )
        self.last_results = results
        return results

    def draw(self, frame: np.ndarray, results: List[dict]):
        for r in results:
            x1, y1, x2, y2 = r["bbox"]
            color = (0, 220, 80) if r["known"] else (0, 140, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, r["name"], (x1, max(y1 - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    def capture_face_crop(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Return a tight crop around the first detected face, or None."""
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(faces) == 0:
            return None
        x, y, w, h = faces[0]
        return frame[y:y+h, x:x+w].copy()

    # ── Private ───────────────────────────────────────────────────────────────
    def _recog_fr(self, frame: np.ndarray) -> List[dict]:
        small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        locs  = _fr.face_locations(rgb, model="hog")
        encs  = _fr.face_encodings(rgb, locs)
        out   = []
        with self._lock:
            for enc, (top, right, bottom, left) in zip(encs, locs):
                x1, y1 = int(left * 2), int(top * 2)
                x2, y2 = int(right * 2), int(bottom * 2)
                name, known = "Unknown", False
                if self.encodings:
                    dists    = _fr.face_distance(self.encodings, enc)
                    best_idx = int(np.argmin(dists))
                    if dists[best_idx] < CFG.face_match_dist:
                        name, known = self.names[best_idx], True
                out.append({"name": name, "bbox": (x1, y1, x2, y2), "known": known})
        return out

    def _recog_haar(self, frame: np.ndarray) -> List[dict]:
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        return [
            {"name": "person", "bbox": (x, y, x+w, y+h), "known": False}
            for (x, y, w, h) in faces
        ]


# Per-mode face recognition frequency (frames between runs)
MODE_FACE_EVERY: Dict[str, int] = {
    Mode.HOME:         3,
    Mode.TRAVEL:       30,
    Mode.OUTSIDE_SAFE: 8,
}
