"""
core/tts.py — Text-to-speech engine.

Chain: edge-tts + pygame  →  pyttsx3  →  silent (log only)
"""

import asyncio
import logging
import os
import queue
import re
import tempfile
import threading
import time
from typing import Optional

from core.config import CFG
from core.state  import (
    shutdown_flag, tts_queue, tts_speaking,
    tts_time_lock, tts_worker_ready, get_mode,
)
from core.config import Mode

log = logging.getLogger("TK.tts")

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    import edge_tts as _edge
    _EDGE_OK = True
except ImportError:
    _EDGE_OK = False

try:
    import pygame
    pygame.mixer.init()
    _PYGAME_OK = True
    log.info("[TTS] pygame ready.")
except Exception as e:
    _PYGAME_OK = False
    log.warning(f"[TTS] pygame unavailable: {e}")

try:
    import pyttsx3 as _px3
    _PYTTSX3_OK = True
except ImportError:
    _PYTTSX3_OK = False

# ── Persistent asyncio loop for edge-tts ─────────────────────────────────────
_async_loop = asyncio.new_event_loop()
threading.Thread(
    target=lambda: (asyncio.set_event_loop(_async_loop), _async_loop.run_forever()),
    daemon=True, name="AsyncLoop"
).start()

# ── Guard patterns for malformed direction strings ────────────────────────────
_BAD_DIR_RE = re.compile(
    r"(from your|on your|close on your|very close on your)\s*[.!,\s]*$",
    re.IGNORECASE,
)
_TRAILING_PREP_RE = re.compile(
    r"\b(your|on|from|at)\s*[.!,]?\s*$",
    re.IGNORECASE,
)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"[.!,]\s*[.!,]+", ".", text)
    return text


def is_safe(text: str) -> bool:
    if not text.strip():
        return False
    if _BAD_DIR_RE.search(text):
        log.warning(f"[TTS] Suppressed (bad dir): {text!r}")
        return False
    if _TRAILING_PREP_RE.search(text):
        log.warning(f"[TTS] Suppressed (trailing prep): {text!r}")
        return False
    return True


def rate_for_mode() -> str:
    return CFG.tts_rate_travel if get_mode() == Mode.TRAVEL else CFG.tts_rate


def _synth_and_play(text: str, rate: str):
    text = _clean(text)
    if not text:
        return

    tmp_path = None
    try:
        if not _EDGE_OK:
            raise RuntimeError("edge_tts not installed")

        tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
        tmp_path = tmp.name
        tmp.close()

        async def _synth():
            comm = _edge.Communicate(text, CFG.tts_voice,
                                     rate=rate, pitch=CFG.tts_pitch)
            await comm.save(tmp_path)

        future = asyncio.run_coroutine_threadsafe(_synth(), _async_loop)
        future.result(timeout=10)

        if not _PYGAME_OK:
            raise RuntimeError("pygame not ready")

        pygame.mixer.music.load(tmp_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
        pygame.mixer.music.unload()
        return

    except Exception as e:
        log.warning(f"[TTS] edge/pygame failed ({e}) — pyttsx3 fallback")

    if not _PYTTSX3_OK:
        log.error("[TTS] pyttsx3 not available. No audio output.")
        return

    done = threading.Event()

    def _speak_pyttsx3():
        try:
            eng = _px3.init()
            eng.say(text)
            eng.runAndWait()
            eng.stop()
        except Exception as ex:
            log.error(f"[TTS] pyttsx3 error: {ex}")
        finally:
            done.set()

    threading.Thread(target=_speak_pyttsx3, daemon=True).start()
    if not done.wait(timeout=CFG.pyttsx3_timeout):
        log.warning("[TTS] pyttsx3 timed out.")

    if tmp_path and os.path.exists(tmp_path):
        try:
            os.remove(tmp_path)
        except OSError:
            pass


# ── Worker thread ─────────────────────────────────────────────────────────────
def _worker():
    global tts_last_clear
    from core.state import tts_last_clear   # noqa — mutable reference
    tts_worker_ready.set()
    while not shutdown_flag.is_set():
        try:
            item = tts_queue.get(timeout=0.5)
            if item is None:
                break
            text, rate = item
            tts_speaking.set()
            _synth_and_play(text, rate)
            time.sleep(0.25)
            tts_speaking.clear()
            with tts_time_lock:
                import core.state as _s
                _s.tts_last_clear = time.time()
            tts_queue.task_done()
        except queue.Empty:
            continue


tts_thread = threading.Thread(target=_worker, daemon=True, name="TTS")


# ── Public API ────────────────────────────────────────────────────────────────
def speak(text: str, priority: bool = False, rate: Optional[str] = None):
    if not is_safe(text):
        return
    tts_worker_ready.wait(timeout=3)
    r = rate or rate_for_mode()
    if priority:
        while not tts_queue.empty():
            try:
                tts_queue.get_nowait()
            except queue.Empty:
                break
    if tts_queue.qsize() < 4:
        tts_queue.put((text, r))
    log.info(f"[SPEAK] {text}")
