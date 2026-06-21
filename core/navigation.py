"""
core/navigation.py — Main camera + detection loop.

Runs on the main thread; all other subsystems are daemon threads.
"""

import logging
import threading
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from core.config    import (
    CFG, Mode, IMPORTANT_OBJECTS, HOME_IGNORE_LABELS,
    VALID_DIRECTIONS, MODE_SETTINGS,
)
from core.state     import (
    shutdown_flag, tts_queue, command_active, safe_scan_running,
    scene_state, face_capture_request,
    get_mode, set_mode_raw, yolo_ref,
)
from core.tts       import speak
from core.faces     import FaceEngine, db_register
from core.memory    import speech_memory, object_alert_memory, person_tracker
from core.nav_utils import (
    normalize_depth, direction_label, depth_to_risk,
    decide_navigation, build_alert_message, truncate_for_mode,
    mode_setting, safe_box_id, build_scene_desc,
)
from core.voice import voice_worker

log = logging.getLogger("TK.nav")


def run_navigation():
    log.info("[Nav] Loading YOLOv8n …")
    from ultralytics import YOLO
    yolo = YOLO("yolov8n.pt")
    yolo_ref[0] = yolo

    log.info("[Nav] Loading MiDaS depth model …")
    midas    = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
    midas.eval()
    midas_tf = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform

    log.info("[Nav] Initialising face engine …")
    face_eng = FaceEngine()

    cap_ref      = [None]
    yolo_list    = [yolo]
    midas_list   = [midas]
    midas_tf_list = [midas_tf]

    threading.Thread(
        target=voice_worker,
        args=(face_eng, cap_ref, yolo_list, midas_list, midas_tf_list),
        daemon=True, name="VoiceWorker",
    ).start()

    if CFG.video_source == "network":
        from core.network_camera import NetworkCameraStream
        log.info(f"[Nav] Waiting for Pi stream on {CFG.stream_host}:{CFG.stream_port} "
                 f"(run pi/pi_stream.py --host <this-laptop-ip> --port {CFG.stream_port} on the Pi) …")
        cap = NetworkCameraStream(
            host=CFG.stream_host, port=CFG.stream_port,
            recv_timeout=CFG.stream_recv_timeout, stale_after=CFG.stream_stale_after,
        )
        speak("Waiting for glasses camera to connect.")
    else:
        cap = cv2.VideoCapture(CFG.camera_idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CFG.frame_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG.frame_h)

    if not cap.isOpened():
        log.error("[Nav] Camera failed to open.")
        speak("Camera failed to open.")
        shutdown_flag.set()
        return
    cap_ref[0] = cap

    cv2.namedWindow("TK Navigation", cv2.WINDOW_NORMAL)

    # Tracking state
    prev_data:  Dict[int, Tuple[float, float]] = {}
    prev_areas: Dict[int, float]               = {}
    ttc_hist:   Dict[int, deque]               = {}

    last_depth   = 0.0
    depth_map: Optional[np.ndarray] = None
    face_cap_frames: List[np.ndarray] = []
    face_cap_last_t  = 0.0
    frame_count  = 0
    window_raised = False
    yolo_res     = None

    log.info("[Nav] Loop started — ESC=quit | H=Home | T=Travel | S=Scan | D=Dump")

    while not shutdown_flag.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame_count += 1
        now  = time.time()
        h, w = frame.shape[:2]
        mode = get_mode()

        # ── Depth estimation ──────────────────────────────────────────────────
        if now - last_depth >= mode_setting("depth_interval"):
            last_depth = now
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            inp = midas_tf(rgb)
            with torch.no_grad():
                pred = midas(inp)
                pred = torch.nn.functional.interpolate(
                    pred.unsqueeze(1), size=frame.shape[:2],
                    mode="bicubic", align_corners=False,
                ).squeeze()
            depth_map = normalize_depth(pred.cpu().numpy())

        # ── Face recognition ──────────────────────────────────────────────────
        face_res = face_eng.recognize(frame)
        face_eng.draw(frame, face_res)
        face_map = {
            (fd["bbox"][0] + fd["bbox"][2]) // 2 // 20: fd
            for fd in face_res
        }
        with scene_state["lock"]:
            scene_state["face_results"] = list(face_res)
        face_events = person_tracker.update(face_res, frame)

        # ── Face capture handshake ────────────────────────────────────────────
        with face_capture_request["lock"]:
            capturing    = face_capture_request["active"]
            capture_name = face_capture_request["name"]

        if capturing:
            crop = face_eng.capture_face_crop(frame)
            if crop is not None and (now - face_cap_last_t) >= CFG.capture_delay:
                face_cap_frames.append(crop)
                face_cap_last_t = now
                n = len(face_cap_frames)
                cv2.putText(frame,
                            f"Capturing {capture_name}: {n}/{CFG.capture_samples}",
                            (8, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 200), 1)

            if len(face_cap_frames) >= CFG.capture_samples:
                ok = db_register(capture_name, face_cap_frames)
                if ok:
                    face_eng.reload()
                with face_capture_request["lock"]:
                    face_capture_request["success"] = ok
                    face_capture_request["done"].set()
                face_cap_frames = []
                face_cap_last_t = 0.0
        else:
            if face_cap_frames:
                face_cap_frames = []
                face_cap_last_t = 0.0

        # ── YOLO object detection / tracking ──────────────────────────────────
        yolo_every = mode_setting("yolo_every")
        do_yolo    = (frame_count % yolo_every == 0)

        zone_risk  = {"left": 0, "center": 0, "right": 0}
        best_msg   = best_label = best_dir = ""
        best_score = 0
        best_danger = False
        det_log    = []

        if do_yolo:
            try:
                yolo_res = yolo.track(frame, persist=True, verbose=False)
            except Exception as e:
                log.warning(f"[YOLO] track() failed: {e} — predict fallback")
                try:
                    yolo_res = yolo.predict(frame, verbose=False)
                except Exception as e2:
                    log.error(f"[YOLO] predict() also failed: {e2}")
                    yolo_res = None

            seen_ids: set = set()

            if yolo_res is not None and yolo_res[0].boxes is not None:
                for box in yolo_res[0].boxes:
                    try:
                        cls   = int(box.cls[0])
                        label = yolo.names[cls]
                    except Exception:
                        continue

                    if mode == Mode.HOME and label in HOME_IGNORE_LABELS:
                        continue
                    if label not in IMPORTANT_OBJECTS:
                        continue
                    try:
                        if float(box.conf[0]) < CFG.confidence_thr:
                            continue
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                    except Exception:
                        continue

                    cx   = max(0, min((x1+x2)//2, w-1))
                    cy   = max(0, min((y1+y2)//2, h-1))
                    area = max(1, (x2-x1)*(y2-y1))
                    direc = direction_label(cx, w)

                    oid = safe_box_id(box)
                    if oid is not None:
                        seen_ids.add(oid)

                    # Resolve display name (person → known face if possible)
                    dname = label
                    if label == "person":
                        bkt = cx // 20
                        for b in (bkt-1, bkt, bkt+1):
                            if b in face_map:
                                fd = face_map[b]
                                dname = fd["name"] if fd["known"] else "unknown person"
                                break

                    # TTC risk
                    ttc_risk = 0
                    if oid is not None and oid in prev_data:
                        pa, pt = prev_data[oid]
                        dA, dt = area - pa, now - pt
                        if dt > 0 and dA > 0:
                            raw_ttc = area / (dA/dt + 1e-9)
                            hist    = ttc_hist.setdefault(oid, deque(maxlen=CFG.ttc_window))
                            if not hist or abs(raw_ttc - hist[-1]) < hist[-1] * 3:
                                hist.append(raw_ttc)
                            if hist:
                                mult = mode_setting("ttc_danger_mult")
                                avg  = sum(hist) / len(hist)
                                if   avg < 1*mult: ttc_risk = 4
                                elif avg < 2*mult: ttc_risk = 3
                                elif avg < 4*mult: ttc_risk = 2
                                else:              ttc_risk = 1
                    if oid is not None:
                        prev_data[oid] = (area, now)

                    # Depth risk
                    drisk, dlabel = (depth_to_risk(float(depth_map[cy, cx]))
                                     if depth_map is not None else (1, "far"))

                    # Movement risk
                    mov, mrisk = "static", 0
                    if oid is not None and oid in prev_areas:
                        ratio = area / max(prev_areas[oid], 1)
                        if   ratio > 1.05: mov, mrisk = "approaching", 2
                        elif ratio < 0.95: mov = "moving away"
                    elif dlabel in ("very close", "close"):
                        mov, mrisk = "unknown", 1
                    if oid is not None:
                        prev_areas[oid] = area

                    total = ttc_risk + drisk + mrisk + IMPORTANT_OBJECTS.get(label, 1)
                    zone_risk[direc] += total
                    det_log.append({
                        "label": dname, "direction": direc,
                        "depth_label": dlabel, "movement": mov,
                        "total_risk": total,
                    })
                    object_alert_memory.refresh(dname, direc)

                    alert_min = mode_setting("alert_min_risk")
                    if total >= alert_min:
                        alert = build_alert_message(dname, direc, total)
                        if alert and total > best_score and \
                                object_alert_memory.should_warn(dname, direc):
                            best_score  = total
                            best_msg    = alert
                            best_danger = total >= CFG.risk_danger
                            best_label  = dname
                            best_dir    = direc

                    cv2.putText(frame, f"{dname}|{dlabel}|{total}",
                                (x1, max(y1-10, 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)

            # Prune stale tracking entries
            for sid in set(prev_data) - seen_ids:
                prev_data.pop(sid, None)
                prev_areas.pop(sid, None)
                ttc_hist.pop(sid, None)

        # ── Navigation decision ───────────────────────────────────────────────
        nav = decide_navigation(zone_risk, det_log)
        with scene_state["lock"]:
            scene_state["zone_risk"]  = dict(zone_risk)
            scene_state["detections"] = list(det_log)
            scene_state["navigation"] = nav

        # ── HUD overlay ───────────────────────────────────────────────────────
        from core.llm import ollama_ok_flag, llama_available
        mc = {Mode.HOME:(100,220,80), Mode.TRAVEL:(0,200,255), Mode.OUTSIDE_SAFE:(0,140,255)}
        ml = {Mode.HOME:"HOME",       Mode.TRAVEL:"TRAVEL",    Mode.OUTSIDE_SAFE:"SAFE"}
        c  = mc.get(mode, (255,255,255))
        llm_status = (
            "LLM: loading…"  if not __import__("core.llm", fromlist=["is_ready"]).is_ready() else
            "LLM: mistral"   if ollama_ok_flag() else
            "LLM: tinyllama" if llama_available() else
            "LLM: keywords"
        )
        hud_lines = [
            (f"MODE: {ml.get(mode, mode.upper())}",                          c),
            (f"L:{zone_risk['left']}  C:{zone_risk['center']}  R:{zone_risk['right']}",
             (255,180,0)),
            (nav,                                                             (80,160,255)),
            (f"Wake: '{CFG.wake_word}' | H T S D ESC",                       (160,160,160)),
            (llm_status, (80,200,80) if (ollama_ok_flag() or llama_available()) else (200,200,80)),
        ]
        for i, (txt, col) in enumerate(hud_lines):
            cv2.putText(frame, txt, (10, 20+i*20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1)

        if safe_scan_running.is_set():
            cv2.putText(frame, "SCANNING…", (w-110, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 80, 255), 1)
        if face_res:
            names_str = ", ".join(fd["name"] for fd in face_res if fd["known"]) or "unknown"
            cv2.putText(frame, f"Faces: {names_str}", (10, h-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 255), 1)

        # ── Auto speech ───────────────────────────────────────────────────────
        if not safe_scan_running.is_set() and not command_active.is_set():
            chosen_msg    = ""
            chosen_danger = False

            if best_msg and best_danger and speech_memory.should_speak(best_msg, True):
                chosen_msg    = best_msg
                chosen_danger = True

            if not chosen_msg and face_events and not tts_speaking.is_set() and \
                    speech_memory.should_speak(face_events[0]):
                chosen_msg = face_events[0]

            if not chosen_msg and speech_memory.nav_changed(nav) and \
                    speech_memory.should_speak(nav):
                chosen_msg = nav

            if not chosen_msg and best_msg and not best_danger and \
                    speech_memory.should_speak(best_msg):
                chosen_msg = best_msg

            if chosen_msg:
                final = truncate_for_mode(chosen_msg)
                speak(final, priority=chosen_danger)
                speech_memory.record(chosen_msg, chosen_danger)
                if best_msg and chosen_msg == best_msg and best_label and best_dir:
                    object_alert_memory.mark_warned(best_label, best_dir)

        # ── Render ────────────────────────────────────────────────────────────
        from core.state import tts_speaking
        if do_yolo and yolo_res is not None:
            try:
                display  = yolo_res[0].plot()
                combined = cv2.addWeighted(display, 0.80, frame, 0.20, 0)
            except Exception:
                combined = frame
        else:
            combined = frame
        cv2.imshow("TK Navigation", combined)

        if not window_raised:
            cv2.setWindowProperty("TK Navigation", cv2.WND_PROP_TOPMOST, 1)
            window_raised = True

        # ── Keyboard shortcuts ────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key in (ord('h'), ord('H')):
            from core.actions import _set_mode
            _set_mode(Mode.HOME)
        elif key in (ord('t'), ord('T')):
            from core.actions import _set_mode
            _set_mode(Mode.TRAVEL)
        elif key in (ord('s'), ord('S')):
            if not safe_scan_running.is_set():
                from core.actions import _set_mode
                from core.scan    import run_safe_scan
                _set_mode(Mode.OUTSIDE_SAFE)
                threading.Thread(
                    target=run_safe_scan,
                    args=(cap, yolo, midas, midas_tf, face_eng),
                    daemon=True, name="SafeScanKey",
                ).start()
        elif key in (ord('d'), ord('D')):
            zr, det, nav_d, frs = _snapshot()
            log.info(f"[Dump]\n{build_scene_desc(zr, det, nav_d, frs)}")
            log.info(f"[Dump] Tracking IDs: {list(prev_data.keys())}")

    log.info("[Nav] Loop exited.")
    shutdown_flag.set()
    tts_queue.put(None)
    cap.release()
    cv2.destroyAllWindows()


def _snapshot():
    with scene_state["lock"]:
        return (
            dict(scene_state["zone_risk"]),
            list(scene_state["detections"]),
            str(scene_state["navigation"]),
            list(scene_state["face_results"]),
        )
