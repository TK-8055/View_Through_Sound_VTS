"""
TK — AI Blind Navigation Assistant
====================================
Hackathon project: real-time computer vision + voice for visually impaired users.

Usage:
    python main.py

Keys (main window):
    H = Home mode | T = Travel mode | S = Safe scan | D = Dump state | ESC = Quit

Wake word:
    "hey tk <command>" — speak in one breath for inline commands
    "hey tk" — then wait for the prompt
"""

import sys
import logging

from core.config import CFG
from core.state  import shutdown_flag, tts_queue
from core.tts    import speak, tts_thread
from core.llm    import init_llm, check_ollama, llama_available, ollama_ok_flag
from core.navigation import run_navigation

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level  = logging.INFO,
    format = "[%(levelname)s %(name)s] %(message)s",
)

# Suppress ultralytics noise
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="ultralytics")


def _print_banner():
    llm_backend = (
        f"Ollama (mistral:latest)" if check_ollama() else
        "llama-cpp-python (local GGUF)" if llama_available() else
        "keyword-only"
    )
    lines = [
        "=" * 62,
        "  TK — AI Blind Navigation Assistant",
        f"  Wake word  : '{CFG.wake_word}'",
        f"  AI engine  : {llm_backend}",
        f"  TTS voice  : {CFG.tts_voice}",
        "=" * 62,
        "  Voice: 'hey tk who is this' / 'hey tk home' / 'hey tk stop'",
        "  Keys : H=Home  T=Travel  S=Scan  D=Dump  ESC=Quit",
        "=" * 62,
    ]
    print("\n".join(lines))


if __name__ == "__main__":
    _print_banner()
    import threading
    threading.Thread(target=init_llm, daemon=True, name="LLMLoader").start()
    tts_thread.start()
    run_navigation()
