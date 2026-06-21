"""
core/scan.py — Outside-Safe 360° environment scan.
"""

import logging
import threading
import time

import cv2
import numpy as np
import torch

from core.config    import CFG, IMPORTANT_OBJECTS, VALID_DIRECTIONS
from core.state     import shutdown_flag, safe_scan_running, scene_state
from core.tts       import speak
from core.nav_utils import normalize_depth, depth_to_risk
from core.memory    import object_alert_memory
from core.faces     import FaceEngine

try:
    import face_recognition as _fr
    _FR_OK = True
except ImportError:
    _FR_OK = False

log = logging.getLogger("TK.scan")


def _sharpness(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def run_safe_scan(cap, yolo, midas, midas_tf, face_engine: FaceEngine):
    safe_scan_running.set()
    log.info("[Scan] Starting 360° scan …")

    speak("Scanning your surroundings. Follow my instructions.", priority=True)
    time.sleep(0.6)

    directions = [
        ("left",   "Turn your head to the left and hold still."),
        ("center", "Now face forward."),
        ("right",  "Now turn your head to the right and hold still."),
    ]

    all_detections, all_faces = [], []

    for dir_key, prompt in directions:
        if shutdown_flag.is_set():
            break
        speak(prompt, priority=True)
        time.sleep(CFG.safe_scan_hold_sec)

        candidates = []
        for _ in range(CFG.safe_scan_capture_burst):
            if shutdown_flag.is_set():
                break
            ret, frame = cap.read()
            if ret:
                candidates.append((_sharpness(frame), frame.copy()))
            time.sleep(0.04)

        if not candidates:
            continue

        best = max(candidates, key=lambda x: x[0])[1]
        h, w = best.shape[:2]

        # Depth
        rgb = cv2.cvtColor(best, cv2.COLOR_BGR2RGB)
        inp = midas_tf(rgb)
        with torch.no_grad():
            pred = midas(inp)
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=best.shape[:2],
                mode="bicubic", align_corners=False,
            ).squeeze()
        depth_map = normalize_depth(pred.cpu().numpy())

        # YOLO detection
        try:
            yolo_res = yolo.track(best, persist=False, verbose=False)
        except Exception:
            yolo_res = yolo.predict(best, verbose=False)

        if yolo_res[0].boxes is not None:
            for box in yolo_res[0].boxes:
                try:
                    cls   = int(box.cls[0])
                    label = yolo.names[cls]
                except Exception:
                    continue
                if label not in IMPORTANT_OBJECTS:
                    continue
                if float(box.conf[0]) < CFG.confidence_thr:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = max(0, min((x1+x2)//2, w-1))
                cy = max(0, min((y1+y2)//2, h-1))
                drisk, dlabel = depth_to_risk(float(depth_map[cy, cx]))
                total = drisk + IMPORTANT_OBJECTS.get(label, 1)
                all_detections.append({
                    "label": label, "scan_dir": dir_key,
                    "depth_label": dlabel, "total_risk": total,
                })

        # Face recognition
        face_res = (
            face_engine._recog_fr(best)
            if _FR_OK and face_engine.encodings
            else face_engine._recog_haar(best)
        )
        for fd in face_res:
            fd["scan_dir"] = dir_key
        all_faces.extend(face_res)

    if shutdown_flag.is_set():
        safe_scan_running.clear()
        return

    # Build scene summary for LLM
    det_lines  = [f"  {d['label']} | {d['scan_dir']} | {d['depth_label']} | risk:{d['total_risk']}"
                  for d in all_detections]
    face_lines = [f"  {'known' if fd['known'] else 'unknown'} ({fd['name']}) | {fd['scan_dir']}"
                  for fd in all_faces]
    scene_text = "\n".join(det_lines + face_lines) or "Nothing detected."

    speak("Got it. Analyzing…", priority=True)

    def _reply(text: str):
        if not shutdown_flag.is_set():
            speak(text, priority=True)

    def _llm_analyze():
        from core.llm import chat
        prompt = (
            f"You are TK, safety AI for a blind person.\n"
            f"360° scan:\n{scene_text}\n\n"
            f"Give exactly 1 sentence: Is it safe? What is the most important nearby hazard?"
        )
        result = chat(prompt)
        if result:
            _reply(result)
        elif not all_detections:
            _reply("Area appears clear. You may stand here safely.")
        else:
            hi = [d for d in all_detections if d["total_risk"] >= 7]
            if hi:
                item = hi[0]
                _reply(f"Caution — {item['label']} {item['depth_label']} on the {item['scan_dir']}.")
            else:
                _reply("Surroundings look mostly clear. No immediate hazards.")
        _passive_watch()

    threading.Thread(target=_llm_analyze, daemon=True, name="ScanLLM").start()


def _passive_watch():
    end   = time.time() + CFG.safe_scan_watch_sec
    spoke = set()
    while time.time() < end and not shutdown_flag.is_set():
        with scene_state["lock"]:
            dets = list(scene_state["detections"])
        for d in dets:
            direc = (d.get("direction") or "").strip()
            if direc not in VALID_DIRECTIONS:
                continue
            key = (d["label"], direc)
            if d["total_risk"] >= CFG.risk_danger and key not in spoke:
                speak(f"Alert! {d['label']} very close on your {direc}.", priority=True)
                spoke.add(key)
        time.sleep(0.5)
    log.info("[Scan] Passive watch ended.")
    safe_scan_running.clear()
