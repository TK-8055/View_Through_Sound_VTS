"""
core/config.py — All tunable constants for TK Navigator.
"""

import os
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class Config:
    # ── Identity ──────────────────────────────────────────────────────────────
    name:      str = "TK"
    wake_word: str = "hey tk"

    # ── Paths ─────────────────────────────────────────────────────────────────
    faces_dir:  str = "tk_faces"
    db_file:    str = "tk_faces_db.json"
    models_dir: str = "tk_models"

    # ── Face registration ─────────────────────────────────────────────────────
    capture_samples:  int   = 5
    capture_delay:    float = 0.40
    face_match_dist:  float = 0.50

    # ── Detection thresholds ──────────────────────────────────────────────────
    confidence_thr: float = 0.50
    depth_interval: float = 0.20

    # ── Risk levels ───────────────────────────────────────────────────────────
    risk_danger:  int = 10
    risk_warning: int = 7
    risk_nearby:  int = 4
    safe_zone:    int = 3

    # ── TTC (time-to-collision) window ────────────────────────────────────────
    ttc_window: int = 5

    # ── LLM (Ollama mistral:latest — best on this machine) ────────────────────
    ollama_host:      str   = "http://localhost:11434"
    ollama_model:     str   = "mistral:latest"
    llm_max_tokens:   int   = 60
    llm_temperature:  float = 0.3
    llm_chat_timeout: float = 8.0

    # ── Fallback llama-cpp-python GGUF ────────────────────────────────────────
    llm_n_ctx:     int = 512
    llm_n_threads: int = field(default_factory=lambda: os.cpu_count() or 4)

    # ── Voice / microphone ────────────────────────────────────────────────────
    voice_timeout:     float = 6.0
    voice_phrase_lim:  float = 10.0
    mic_energy_min:    int   = 100
    mic_energy_threshold: int = 300
    post_tts_cooldown: float = 0.8

    # ── Camera ────────────────────────────────────────────────────────────────
    camera_idx: int = 0
    frame_w:    int = 320
    frame_h:    int = 240

    # ── Video source: local webcam vs. Raspberry-Pi network stream ─────────────
    # "local"   -> cv2.VideoCapture(camera_idx), same as before.
    # "network" -> the laptop listens on stream_host:stream_port and the Pi
    #              (running pi/pi_stream.py) connects in and streams frames.
    # All three are overridable via environment variables so you don't have to
    # edit this file: TK_VIDEO_SOURCE, TK_STREAM_HOST, TK_STREAM_PORT.
    video_source:        str   = field(
        default_factory=lambda: os.environ.get("TK_VIDEO_SOURCE", "network"))
    stream_host:         str   = field(
        default_factory=lambda: os.environ.get("TK_STREAM_HOST", "0.0.0.0"))
    stream_port:         int   = field(
        default_factory=lambda: int(os.environ.get("TK_STREAM_PORT", "8000")))
    stream_recv_timeout: float = 5.0   # seconds of silence before we drop a stalled Pi connection
    stream_stale_after:  float = 2.0   # seconds since last frame before .read() reports "no frame"

    # ── TTS ───────────────────────────────────────────────────────────────────
    tts_voice:       str = "en-US-AriaNeural"
    tts_rate:        str = "+0%"
    tts_rate_travel: str = "+20%"
    tts_pitch:       str = "+0Hz"
    pyttsx3_timeout: float = 5.0

    # ── Cooldowns ─────────────────────────────────────────────────────────────
    cooldown_sec:           float = 3.0
    nav_repeat_min_sec:     float = 15.0
    object_forget_sec:      float = 6.0
    person_disappear_sec:   float = 45.0
    person_reannounce_sec:  float = 60.0
    response_cache_ttl:     float = 8.0

    # ── Safe scan ─────────────────────────────────────────────────────────────
    safe_scan_capture_burst: int   = 10
    safe_scan_hold_sec:      float = 1.2
    safe_scan_watch_sec:     float = 30.0

    # ── Conversation memory ───────────────────────────────────────────────────
    conv_history_turns: int = 4


CFG = Config()

# Ensure required directories exist
os.makedirs(CFG.faces_dir,  exist_ok=True)
os.makedirs(CFG.models_dir, exist_ok=True)


# ── Per-mode settings ─────────────────────────────────────────────────────────
class Mode:
    HOME         = "home"
    TRAVEL       = "travel"
    OUTSIDE_SAFE = "outside_safe"


MODE_SETTINGS: Dict[str, dict] = {
    Mode.HOME: {
        "yolo_every":       5,
        "face_recog_every": 3,
        "depth_interval":   0.40,
        "tts_max_words":    None,
        "ttc_danger_mult":  1.5,
        "alert_min_risk":   CFG.risk_danger,
    },
    Mode.TRAVEL: {
        "yolo_every":       1,
        "face_recog_every": 30,
        "depth_interval":   0.20,
        "tts_max_words":    7,
        "ttc_danger_mult":  1.0,
        "alert_min_risk":   CFG.risk_warning,
    },
    Mode.OUTSIDE_SAFE: {
        "yolo_every":       2,
        "face_recog_every": 8,
        "depth_interval":   0.25,
        "tts_max_words":    None,
        "ttc_danger_mult":  1.0,
        "alert_min_risk":   CFG.risk_nearby,
    },
}

# Labels suppressed while in HOME mode (furniture, household items)
HOME_IGNORE_LABELS = {
    "chair","bench","couch","sofa","bed","dining table","potted plant",
    "tv","laptop","book","clock","vase","scissors","teddy bear",
    "hair drier","toothbrush","bottle","cup","bowl",
    "sink","refrigerator","microwave","oven","toaster",
}

# Risk weight per object class
IMPORTANT_OBJECTS: Dict[str, int] = {
    "person":3,"car":5,"bus":5,"truck":5,"motorcycle":4,"bicycle":3,
    "dog":2,"cat":1,"chair":1,"bench":1,"pole":2,"stairs":4,
    "traffic light":4,"fire hydrant":2,"stop sign":3,"suitcase":1,
    "backpack":1,"fire":5,"knife":4,
}

# Valid horizontal zones
VALID_DIRECTIONS = frozenset({"left", "center", "right"})

# Danger message prefixes — never truncated in Travel mode
DANGER_PREFIXES = ("danger", "stop.", "warning")
