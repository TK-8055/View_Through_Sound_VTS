"""
core/voice.py — Wake-word detection, STT, intent classification, action routing.
"""

import difflib
import logging
import re
import threading
import time
from typing import Optional, List

import speech_recognition as sr

from core.config import CFG, Mode, VALID_DIRECTIONS
from core.state  import (
    shutdown_flag, tts_speaking, tts_time_lock,
    command_active, safe_scan_running,
    get_mode, set_mode_raw, conv_add, conv_get,
    scene_state, face_capture_request,
)
from core.tts       import speak
from core.memory    import cache_get, cache_set, cache_clear
from core.nav_utils import build_scene_desc, direction_label, mode_setting

log = logging.getLogger("TK.voice")

# ── Wake word variants ────────────────────────────────────────────────────────
WAKE_VARIANTS = frozenset({
    "hey tk", "tk", "t k", "teak", "take", "tech", "teke",
    "decay", "okay tk", "hey teak", "hey take", "hey tech",
    "atk", "htk", "stk",
})

# ── Name extraction patterns ──────────────────────────────────────────────────
_NAME_PATTERNS = [
    re.compile(r"\bas\s+([A-Za-z]+)",          re.IGNORECASE),
    re.compile(r"\bnamed?\s+([A-Za-z]+)",      re.IGNORECASE),
    re.compile(r"\bthis\s+is\s+([A-Za-z]+)",  re.IGNORECASE),
    re.compile(r"\bmeet\s+([A-Za-z]+)",        re.IGNORECASE),
    re.compile(r"\bcall\s+(?:him|her|them)\s+([A-Za-z]+)", re.IGNORECASE),
    re.compile(r"\bknow\s+(?:him|her|them)\s+as\s+([A-Za-z]+)", re.IGNORECASE),
]

_RESERVED_NAMES = frozenset({
    "tk","teak","take","tech","teke","decay","atk","htk","stk",
    "me","you","him","her","them","this","that","a","the","i",
    "okay","hey","save","person","someone","unknown","who","see","got",
})

_REGISTER_PHRASES = [
    "save this person","register this person","remember this person",
    "this is my friend","add person","save as",
    "his name is","her name is",
]

CMD_POST_TTS_COOLDOWN = 0.5
_INLINE_MIN_CHARS = 8
_INLINE_MIN_WORDS = 2


# ── Helpers ───────────────────────────────────────────────────────────────────
def _is_wake(text: str) -> bool:
    t = text.lower()
    return any(v in t for v in (WAKE_VARIANTS | {CFG.wake_word.lower()}))


def _inline_command(text: str) -> Optional[str]:
    lower = text.lower().strip()
    variants = sorted(WAKE_VARIANTS | {CFG.wake_word.lower()}, key=len, reverse=True)
    rest = lower
    for v in variants:
        if rest.startswith(v):
            rest = rest[len(v):].strip(" ,.!?")
            break
        idx = rest.find(v)
        if idx != -1:
            rest = rest[idx + len(v):].strip(" ,.!?")
            break
    if len(rest) >= _INLINE_MIN_CHARS and len(rest.split()) >= _INLINE_MIN_WORDS:
        return rest
    return None


def _fuzzy(text: str, phrases: list, thr: float = 0.60) -> bool:
    for p in phrases:
        if difflib.SequenceMatcher(None, text, p).ratio() >= thr:
            return True
    return False


def _listen(rec: sr.Recognizer, mic: sr.Microphone,
            timeout: float, phrase_limit: float,
            label: str = "LISTEN") -> Optional[str]:
    try:
        with mic as src:
            audio = rec.listen(src, timeout=timeout, phrase_time_limit=phrase_limit)
        text = rec.recognize_google(audio).strip()
        log.info(f"[{label}] '{text}'")
        return text
    except (sr.WaitTimeoutError, sr.UnknownValueError):
        return None
    except sr.RequestError as e:
        log.warning(f"[{label}] STT error: {e}")
        return None
    except Exception as e:
        log.warning(f"[{label}] unexpected: {e}")
        return None


# ── Intent classification (keyword-first, <1 ms) ─────────────────────────────
def classify_intent(utterance: str) -> dict:
    u = utterance.lower().strip()

    if any(x in u for x in ["home mode","indoor mode","indoors"]) or u in ("home","indoor"):
        return {"intent": "set_mode_home",   "confidence": 0.95}
    if any(x in u for x in ["travel mode","walking mode","navigation mode","outdoors"]) or \
            u in ("travel","walk","navigate"):
        return {"intent": "set_mode_travel", "confidence": 0.95}
    if any(x in u for x in ["safe mode","outside safe","am i safe","is it safe",
                              "check surroundings"]) or u in ("safe","scan","outside"):
        return {"intent": "set_mode_safe",   "confidence": 0.95}
    if any(x in u for x in ["stop","danger","help me","freeze","emergency","mayday"]):
        return {"intent": "emergency_stop",  "confidence": 0.99}

    register_kw = ["this is","meet ","remember ","save this","save as",
                   "his name is","her name is","register","add person"]
    if any(x in u for x in register_kw) or _fuzzy(u, _REGISTER_PHRASES):
        return {"intent": "register_face",   "confidence": 0.85}

    if any(x in u for x in ["who is","who's","who are","identify","recognize","that person"]):
        return {"intent": "identify_person", "confidence": 0.90}
    if any(x in u for x in ["describe","what do you see","surroundings","around me",
                              "look around","what is around"]):
        return {"intent": "describe_scene",  "confidence": 0.85}
    if any(x in u for x in ["which way","can i go","navigate","move forward",
                              "walk","path","direction","how do i get"]):
        return {"intent": "navigation_help", "confidence": 0.85}
    if any(x in u for x in ["face manager","manage faces","open manager"]):
        return {"intent": "open_face_manager","confidence": 0.90}

    return {"intent": "ai_chat", "confidence": 0.60}


# ── Name extraction ───────────────────────────────────────────────────────────
def extract_name(utterance: str) -> Optional[str]:
    def valid(n): return bool(n) and len(n) >= 2 and n.lower() not in _RESERVED_NAMES

    for pat in _NAME_PATTERNS:
        m = pat.search(utterance)
        if m:
            name = m.group(1).strip()
            if valid(name):
                return name

    for w in reversed(utterance.split()):
        c = re.sub(r"[^A-Za-z]", "", w)
        if c and c[0].isupper() and valid(c):
            return c

    return None


# ── Sensor snapshot ───────────────────────────────────────────────────────────
def instant_reply() -> str:
    with scene_state["lock"]:
        zr  = dict(scene_state.get("zone_risk",    {"left":0,"center":0,"right":0}))
        det = list(scene_state.get("detections",   []))
        nav = str(scene_state.get("navigation",    "unknown"))
        frs = list(scene_state.get("face_results", []))

    parts = []

    if max(zr.values(), default=0) == 0:
        parts.append("The path ahead looks clear.")
    else:
        parts.append(nav)

    if det:
        top = sorted(det, key=lambda d: d.get("total_risk", 0), reverse=True)[0]
        d   = top.get("direction", "")
        if d in VALID_DIRECTIONS:
            loc = {"left":"on your left","center":"ahead","right":"on your right"}[d]
            parts.append(f"Closest: {top['label']} {top.get('depth_label','')} {loc}.")

    known = [f["name"] for f in frs if f.get("known")]
    unkn  = sum(1 for f in frs if not f.get("known"))
    if known:
        parts.append(f"I can see {', '.join(known)}.")
    elif unkn:
        parts.append(f"{'One' if unkn==1 else unkn} unknown person nearby.")

    mode_label = {"home":"home","travel":"travel","outside_safe":"outside safe"}.get(get_mode(), get_mode())
    parts.append(f"Mode: {mode_label}.")
    return " ".join(parts)


# ── Voice worker (main thread for mic access) ──────────────────────────────────
def voice_worker(face_engine, cap_ref, yolo_ref, midas_ref, midas_tf_ref):
    from core.actions import ActionRouter
    rec = sr.Recognizer()
    rec.energy_threshold                  = CFG.mic_energy_threshold
    rec.dynamic_energy_threshold          = True
    rec.dynamic_energy_adjustment_damping = 0.10
    rec.pause_threshold                   = 0.6
    rec.phrase_threshold                  = 0.2
    rec.non_speaking_duration             = 0.4

    router = ActionRouter(face_engine, cap_ref, yolo_ref, midas_ref, midas_tf_ref)
    mic    = sr.Microphone()

    log.info("[Voice] Calibrating microphone …")
    with mic as src:
        rec.adjust_for_ambient_noise(src, duration=2)
    rec.energy_threshold = max(rec.energy_threshold, CFG.mic_energy_min)
    log.info(f"[Voice] Energy threshold: {rec.energy_threshold:.0f}")

    speak(f"Hi, I'm {CFG.name}. Say '{CFG.wake_word}' to talk to me.")

    while not shutdown_flag.is_set():
        if tts_speaking.is_set():
            time.sleep(0.1)
            continue

        with tts_time_lock:
            import core.state as _s
            since = time.time() - _s.tts_last_clear
        if since < CFG.post_tts_cooldown:
            time.sleep(0.05)
            continue

        heard = _listen(rec, mic, timeout=3, phrase_limit=6, label="WAKE")
        if not heard:
            continue

        # Shutdown phrase
        if any(kw in heard.lower() for kw in [
                f"stop {CFG.name.lower()}", f"exit {CFG.name.lower()}", "goodbye tk"
        ]):
            speak("Shutting down. Stay safe.", priority=True)
            time.sleep(2)
            shutdown_flag.set()
            break

        if not _is_wake(heard):
            continue

        command_active.set()
        try:
            # Inline command: "hey tk describe" in one breath
            inline = _inline_command(heard)
            if inline:
                log.info(f"[Voice] Inline: '{inline}'")
                intent_obj = classify_intent(inline)
                router.handle(intent_obj, inline)
                continue

            speak("Yeah?", priority=True)
            while tts_speaking.is_set() and not shutdown_flag.is_set():
                time.sleep(0.05)
            time.sleep(CMD_POST_TTS_COOLDOWN + 0.2)

            command = None
            for attempt in range(2):
                command = _listen(rec, mic,
                                  timeout=CFG.voice_timeout,
                                  phrase_limit=CFG.voice_phrase_lim,
                                  label=f"CMD-{attempt+1}")
                if command:
                    break
                if attempt == 0:
                    speak("Go ahead.", priority=True)
                    while tts_speaking.is_set() and not shutdown_flag.is_set():
                        time.sleep(0.05)
                    time.sleep(0.3)

            if not command:
                speak("I didn't catch that. Try again.")
                continue

            intent_obj = classify_intent(command)
            log.info(f"[Voice] Intent: {intent_obj}")
            router.handle(intent_obj, command)

        finally:
            threading.Timer(2.0, command_active.clear).start()
