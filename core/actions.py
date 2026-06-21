"""
core/actions.py — Routes classified intents to concrete handlers.
"""

import logging
import threading
import time
from typing import Optional

from core.config  import CFG, Mode, VALID_DIRECTIONS
from core.state   import (
    get_mode, set_mode_raw, shutdown_flag,
    safe_scan_running, scene_state, face_capture_request,
    conv_add, conv_get,
)
from core.tts     import speak
from core.memory  import cache_get, cache_set, cache_clear
from core.nav_utils import direction_label, build_scene_desc, mode_setting

log = logging.getLogger("TK.actions")


def _set_mode(new_mode: str):
    from core.state import yolo_ref
    set_mode_raw(new_mode)
    cache_clear()

    yolo = yolo_ref[0]
    if yolo is not None:
        try:
            yolo.predictor = None
        except Exception:
            pass

    labels = {
        Mode.HOME:         "Home mode. Focusing on people and hazards.",
        Mode.TRAVEL:       "Travel mode. Full navigation active.",
        Mode.OUTSIDE_SAFE: "Outside safe mode. Say scan to begin.",
    }
    speak(labels.get(new_mode, "Mode changed."), priority=True)
    log.info(f"[Mode] → {new_mode}")


class ActionRouter:
    def __init__(self, face_engine, cap_ref, yolo_ref, midas_ref, midas_tf_ref):
        self.face_engine  = face_engine
        self._cap         = cap_ref
        self._yolo        = yolo_ref
        self._midas       = midas_ref
        self._midas_tf    = midas_tf_ref

    def handle(self, intent_obj: dict, raw: str):
        intent = intent_obj.get("intent", "ai_chat")
        log.info(f"[Action] {intent}")
        dispatch = {
            "set_mode_home":     lambda: _set_mode(Mode.HOME),
            "set_mode_travel":   lambda: _set_mode(Mode.TRAVEL),
            "set_mode_safe":     self._do_safe_scan,
            "register_face":     lambda: self._do_register(raw),
            "identify_person":   self._do_identify,
            "describe_scene":    self._do_describe,
            "navigation_help":   self._do_nav_help,
            "emergency_stop":    self._do_emergency,
            "open_face_manager": self._do_open_manager,
            "ai_chat":           lambda: self._do_chat(raw),
        }
        dispatch.get(intent, lambda: self._do_chat(raw))()

    # ── Handlers ──────────────────────────────────────────────────────────────
    def _do_chat(self, utterance: str):
        from core.voice import instant_reply
        from core.llm   import chat

        cached  = cache_get("ai_chat")
        instant = cached or instant_reply()
        speak(instant, priority=True)
        cache_set("ai_chat", instant)
        conv_add("user", utterance)

        with scene_state["lock"]:
            zr  = dict(scene_state["zone_risk"])
            det = list(scene_state["detections"])
            nav = str(scene_state["navigation"])
            frs = list(scene_state["face_results"])

        scene_ctx    = build_scene_desc(zr, det, nav, frs)
        history_text = "".join(
            f"{'User' if m['role']=='user' else 'TK'}: {m['content']}\n"
            for m in conv_get()[-4:]
        )
        prompt = (
            f"Environment:\n{scene_ctx}\n\n"
            f"Conversation:\n{history_text}"
            f"User: {utterance}\nTK:"
        )

        def _background():
            reply = chat(prompt)
            if reply and reply.strip() != instant.strip():
                conv_add("assistant", reply)
                cache_set("ai_chat", reply)
                speak(reply)

        threading.Thread(target=_background, daemon=True, name="ChatWorker").start()

    def _do_describe(self):
        from core.voice import instant_reply
        from core.llm   import chat

        cached = cache_get("describe")
        if cached:
            speak(cached, priority=True)
            return

        instant = instant_reply()
        cache_set("describe", instant)
        speak(instant, priority=True)

        with scene_state["lock"]:
            zr  = dict(scene_state["zone_risk"])
            det = list(scene_state["detections"])
            nav = str(scene_state["navigation"])
            frs = list(scene_state["face_results"])

        prompt = (
            f"Describe surroundings in 1 sentence. Be specific.\n"
            f"Data:\n{build_scene_desc(zr, det, nav, frs)}\nDescription:"
        )

        def _background():
            r = chat(prompt)
            if r and r.strip() != instant.strip():
                cache_set("describe", r)
                speak(r)

        threading.Thread(target=_background, daemon=True, name="DescribeWorker").start()

    def _do_nav_help(self):
        cached = cache_get("nav")
        if cached:
            speak(cached, priority=True)
            return
        with scene_state["lock"]:
            nav = str(scene_state["navigation"])
        cache_set("nav", nav)
        speak(nav, priority=True)

    def _do_safe_scan(self):
        if safe_scan_running.is_set():
            speak("A scan is already running.", priority=True)
            return
        _set_mode(Mode.OUTSIDE_SAFE)
        time.sleep(0.4)
        cap   = self._cap[0]
        yolo  = self._yolo[0]
        midas = self._midas[0]
        tf    = self._midas_tf[0]
        if cap is None or yolo is None:
            speak("Navigation not ready. Try again.")
            return
        from core.scan import run_safe_scan
        threading.Thread(
            target=run_safe_scan,
            args=(cap, yolo, midas, tf, self.face_engine),
            daemon=True, name="SafeScanWorker",
        ).start()

    def _do_register(self, utterance: str):
        from core.voice import extract_name
        name = extract_name(utterance)
        if not name:
            speak("I couldn't catch the name. Say: hey tk, save this person as John.")
            return
        from core.voice import _RESERVED_NAMES
        if name.lower() in _RESERVED_NAMES:
            speak(f"'{name}' is a reserved word. Please use a different name.")
            return

        with face_capture_request["lock"]:
            face_capture_request.update({"active": True, "name": name, "success": False})
            face_capture_request["done"].clear()
        speak(f"I'll remember {name}. Please have {name} look at the camera.")

        def _wait():
            done = face_capture_request["done"].wait(timeout=15)
            with face_capture_request["lock"]:
                success = face_capture_request["success"]
                face_capture_request["active"] = False
            if done and success:
                speak(f"Got it. I'll recognize {name} from now on.", priority=True)
            else:
                speak(f"Had trouble seeing {name}. Try again in better light.", priority=True)

        threading.Thread(target=_wait, daemon=True).start()

    def _do_identify(self):
        with scene_state["lock"]:
            frs = list(scene_state["face_results"])
        if not frs:
            speak("I don't see anyone clearly right now.")
            return
        parts = []
        for fd in frs:
            x1, _, x2, _ = fd["bbox"]
            pos  = direction_label((x1 + x2) // 2, CFG.frame_w)
            loc  = {"left":"on your left","center":"in front of you",
                    "right":"on your right"}.get(pos, "ahead")
            parts.append(f"{fd['name']} is {loc}" if fd["known"]
                         else f"Unknown person {loc}")
        speak(". ".join(parts) + ".", priority=True)

    def _do_emergency(self):
        speak("Stop! Stay exactly where you are.", priority=True)

    def _do_open_manager(self):
        speak("Opening face manager.", priority=True)
        time.sleep(0.5)
        from ui.face_manager import open_face_manager
        threading.Thread(target=open_face_manager, args=(self.face_engine,),
                         daemon=False, name="FaceManager").start()
