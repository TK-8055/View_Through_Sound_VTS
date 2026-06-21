"""
core/llm.py — Local LLM engine.

Primary  : Ollama with mistral:latest  (best available on this machine)
Fallback : llama-cpp-python with TinyLlama GGUF
Last     : keyword-only (no generation)
"""

import os
import shutil
import threading
import logging
from typing import Optional

from core.config import CFG

log = logging.getLogger("TK.llm")

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    import requests as _req
    _REQUESTS_OK = True
except ImportError:
    _REQUESTS_OK = False

try:
    from llama_cpp import Llama
    _LLAMA_OK = True
except ImportError:
    _LLAMA_OK = False

# ── Internal state ────────────────────────────────────────────────────────────
_llm_instance: Optional["Llama"] = None
_llm_lock  = threading.Lock()
_llm_ready = threading.Event()
_ollama_ok = False

# ── Public helpers ────────────────────────────────────────────────────────────
def ollama_ok_flag() -> bool:
    return _ollama_ok

def llama_available() -> bool:
    return _LLAMA_OK and _llm_instance is not None

def is_ready() -> bool:
    return _llm_ready.is_set()


def check_ollama() -> bool:
    """Probe the local Ollama server and confirm mistral:latest is pulled."""
    if not _REQUESTS_OK:
        return False
    try:
        r = _req.get(f"{CFG.ollama_host}/api/tags", timeout=2)
        if r.status_code != 200:
            return False
        names = [m["name"] for m in r.json().get("models", [])]
        # Accept "mistral:latest" or bare "mistral"
        return any(CFG.ollama_model in n for n in names)
    except Exception:
        return False


# ── Init (runs in a background thread) ───────────────────────────────────────
def init_llm():
    global _ollama_ok, _llm_instance

    _ollama_ok = check_ollama()
    if _ollama_ok:
        log.info(f"[LLM] Ollama ready — {CFG.ollama_model}")
        _llm_ready.set()
        return

    if not _LLAMA_OK:
        log.warning("[LLM] No backend available — keyword-only mode.")
        _llm_ready.set()
        return

    _GGUF_MODELS = [
        (
            "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
            "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
            "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        ),
    ]

    for local_name, repo, hf_file in _GGUF_MODELS:
        dest = os.path.join(CFG.models_dir, local_name)
        if not os.path.exists(dest):
            if not _download_gguf(repo, hf_file, dest):
                continue
        try:
            log.info(f"[LLM] Loading {local_name} …")
            with _llm_lock:
                _llm_instance = Llama(
                    model_path   = dest,
                    n_ctx        = CFG.llm_n_ctx,
                    n_threads    = CFG.llm_n_threads,
                    n_gpu_layers = -1,
                    verbose      = False,
                )
            try:
                _llm_instance("Hello.", max_tokens=1, echo=False)
            except Exception as e:
                log.debug(f"[LLM] pre-warm note: {e}")
            log.info(f"[LLM] ✓ {local_name} loaded.")
            break
        except Exception as e:
            log.warning(f"[LLM] Could not load {local_name}: {e}")

    _llm_ready.set()


def _download_gguf(repo: str, filename: str, dest: str) -> bool:
    try:
        from huggingface_hub import hf_hub_download
        log.info(f"[LLM] Downloading {filename} …")
        tmp = hf_hub_download(repo_id=repo, filename=filename,
                              local_dir=CFG.models_dir)
        if tmp != dest:
            shutil.copy2(tmp, dest)
        return True
    except Exception as e:
        log.warning(f"[LLM] Download failed: {e}")
        return False


# ── Inference ─────────────────────────────────────────────────────────────────
def call_model(prompt: str, system: str = "", timeout: float = None) -> str:
    """
    Send a prompt to whichever backend is available.
    Returns an empty string on failure / timeout.
    """
    if not _llm_ready.is_set():
        return ""

    t = timeout or CFG.llm_chat_timeout

    if _ollama_ok:
        return _ollama_infer(prompt, system, t)

    if _LLAMA_OK and _llm_instance is not None:
        return _llama_infer(prompt, system, t)

    return ""


def chat(user_text: str) -> str:
    """High-level chat — applies TK system prompt."""
    system = (
        "You are TK, a calm, concise AI assistant helping a visually impaired person. "
        "Reply in exactly 1 short sentence. Be direct. "
        "Never start with 'I' or 'As an AI'."
    )
    return call_model(user_text, system=system)


# ── Ollama backend ────────────────────────────────────────────────────────────
def _ollama_infer(prompt: str, system: str, timeout: float) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    result = [None]

    def _run():
        try:
            r = _req.post(
                f"{CFG.ollama_host}/api/chat",
                json={
                    "model":   CFG.ollama_model,
                    "messages": messages,
                    "stream":  False,
                    "options": {
                        "num_predict": CFG.llm_max_tokens,
                        "temperature": CFG.llm_temperature,
                    },
                },
                timeout=timeout + 2,
            )
            result[0] = r.json()["message"]["content"].strip()
        except Exception as e:
            log.warning(f"[LLM/Ollama] {e}")

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=timeout)
    return result[0] or ""


# ── llama-cpp backend ─────────────────────────────────────────────────────────
def _llama_infer(prompt: str, system: str, timeout: float) -> str:
    full = (
        f"<|system|>{system}</s>\n<|user|>{prompt}</s>\n<|assistant|>"
        if system else
        f"<|user|>{prompt}</s>\n<|assistant|>"
    )
    result = [None]
    err    = [None]

    def _run():
        try:
            with _llm_lock:
                out = _llm_instance(
                    full,
                    max_tokens  = CFG.llm_max_tokens,
                    temperature = CFG.llm_temperature,
                    stop        = ["</s>", "<|user|>", "<|system|>", "\n\n"],
                    echo        = False,
                )
            result[0] = out["choices"][0]["text"].strip()
        except Exception as e:
            err[0] = e

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=timeout)
    if t.is_alive():
        log.warning("[LLM] Inference timed out.")
        return ""
    if err[0]:
        log.warning(f"[LLM] Inference error: {err[0]}")
        return ""
    return result[0] or ""
