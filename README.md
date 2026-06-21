# TK — AI Blind Navigation Assistant

Real-time computer vision + voice system that helps visually impaired people
navigate safely — indoors and outdoors. Runs 100 % locally after first model
download. No cloud API required.

---

## What it does

| Feature | How |
|---|---|
| Obstacle detection | YOLOv8n + MiDaS depth → zone risk scores |
| Voice commands | Wake-word ("hey tk") + Google STT |
| Natural language replies | Ollama `mistral:latest` local LLM |
| Face recognition | dlib HOG or Haar cascade fallback |
| Three operating modes | Home / Travel / Outside-Safe scan |
| 360° environment scan | Multi-direction burst capture + LLM analysis |
| Spoken navigation | edge-tts (online) → pyttsx3 (offline) |

---

## Quick start

```bash
# 1. Clone
git clone https://github.com/UnisysUIP/2026-AI-Based-Smart-Glass-for-Assistive-Navigation-for-blind

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Make sure Ollama is running with mistral
ollama serve                  # in a separate terminal
ollama pull mistral           # one-time ~4.4 GB download (already done)

# 5. Run
python main.py
```

---

## Architecture: Pi streams the camera, laptop does the AI

By default this project now runs in **split mode**: a Raspberry Pi (in
the glasses) does nothing but capture the camera feed and stream it
over WiFi; your laptop receives that stream and runs all the heavy AI
(YOLO, MiDaS depth, face recognition, the LLM). The Pi never has to run
any of the ML models, so even a Pi Zero / Pi 3 is enough on that end.

```
┌─────────────────────┐   WiFi, JPEG frames    ┌──────────────────────────┐
│ Raspberry Pi         │  ─────────────────────>│ Laptop                  │
│ pi/pi_stream.py      │   over a TCP socket     │ python main.py          │
│ - capture camera     │                         │ - core/network_camera.py│
│ - JPEG encode        │                         │   receives the stream   │
│ - send (1 frame at   │                         │ - YOLO / MiDaS / faces  │
│   a time, no backlog)│                         │ - LLM, TTS, voice       │
└─────────────────────┘                         └──────────────────────────┘
```

### 1. Run the laptop side (as before)

```bash
pip install -r requirements.txt
ollama serve                  # in a separate terminal
python main.py
```

It will print `Waiting for Pi stream on 0.0.0.0:8000 …` and open the
"TK Navigation" window — it'll stay idle (no detections) until the Pi
connects.

### 2. Run the Pi side

On the Raspberry Pi (with a USB webcam or the Pi Camera Module attached):

```bash
# one-time setup on the Pi
pip install -r pi/requirements-pi.txt --break-system-packages

# find your laptop's LAN IP first (on the laptop): 
#   Windows: ipconfig   |  macOS/Linux: ifconfig or ip addr

python3 pi/pi_stream.py --host 192.168.1.50 --port 8000
```

Replace `192.168.1.50` with your laptop's actual IP address on the same
WiFi network. Both devices must be on the same network, and the
laptop's firewall must allow inbound connections on port 8000 (the
first time you run `main.py` your OS may prompt you to allow this).

Useful `pi_stream.py` flags (`python3 pi/pi_stream.py --help` for all):

| Flag | Default | Purpose |
|---|---|---|
| `--width` / `--height` | 320 / 240 | Capture resolution |
| `--fps` | 15 | Target capture/stream rate |
| `--quality-max` / `--quality-min` | 70 / 30 | JPEG quality ceiling/floor — auto-adjusts between these under bandwidth pressure |
| `--backend` | auto | `picamera2` (Pi Camera Module) or `opencv` (USB webcam); `auto` tries Picamera2 first |
| `--device` | 0 | OpenCV camera index, for USB webcams |

### Switching back to a local webcam (no Pi)

Set an environment variable before running `main.py`:

```bash
# Windows (PowerShell)
$env:TK_VIDEO_SOURCE = "local"; python main.py
# macOS / Linux
TK_VIDEO_SOURCE=local python main.py
```

### How the streaming link avoids RAM problems

The original concern with Pi → laptop video streaming over WiFi is
memory blowing up on either end if frames arrive faster than they can
be sent or processed — e.g. a naive `queue.Queue()` filling up forever
on a slow link. This implementation avoids that by construction:

- **No frame is ever queued, on either end.** The Pi keeps only the
  single most-recent captured frame; the laptop keeps only the single
  most-recent received frame. A new frame always overwrites the old
  one — there's no list/queue that can grow.
- **Adaptive JPEG quality.** If the Pi notices sends are taking longer
  than expected (bandwidth-limited WiFi), it automatically lowers JPEG
  quality and, if needed, frame resolution — then raises them back when
  the link is fast again.
- **Bounded, validated reads.** The laptop reads frames using an exact
  length-prefixed protocol with a hard cap on the claimed frame size,
  so a corrupted packet can't make it try to allocate a huge buffer.
- **Clean auto-reconnect.** If WiFi drops or either side restarts, both
  ends reconnect automatically (the Pi with exponential backoff) without
  leaking sockets or threads.

---

## Voice commands

| Say | Effect |
|---|---|
| `hey tk` | Wake + wait for command |
| `hey tk describe` | Instant scene description |
| `hey tk who is this` | Identify people in frame |
| `hey tk home` | Switch to Home mode |
| `hey tk travel` | Switch to Travel mode |
| `hey tk scan` | 360° Outside-Safe scan |
| `hey tk save this person as <name>` | Register a face |
| `hey tk stop` | Emergency stop alert |
| `stop tk` / `goodbye tk` | Shutdown |

---

## Keyboard shortcuts (main window focused)

| Key | Action |
|---|---|
| `H` | Home mode |
| `T` | Travel mode |
| `S` | Safe scan |
| `D` | Dump scene state to log |
| `ESC` | Quit |

---

## Project layout

```
tk_navigator/
├── main.py              # Entry point (laptop)
├── requirements.txt
├── core/
│   ├── config.py        # All constants and mode settings
│   ├── state.py         # Shared threading state
│   ├── llm.py           # Ollama / llama-cpp inference
│   ├── tts.py           # Text-to-speech (edge-tts + pyttsx3)
│   ├── faces.py         # Face DB + recognition engine
│   ├── memory.py        # Speech cooldowns, object de-dup, person tracker
│   ├── nav_utils.py     # Pure navigation math helpers
│   ├── voice.py         # Wake-word, STT, intent classifier
│   ├── actions.py       # Intent → action dispatcher
│   ├── scan.py          # 360° outside-safe scan
│   ├── navigation.py    # Main camera + detection loop
│   └── network_camera.py# Receives the Pi's video stream (RAM-safe)
├── pi/
│   ├── pi_stream.py     # Runs ON the Raspberry Pi — captures + streams
│   └── requirements-pi.txt
└── ui/
    └── face_manager.py  # Tkinter face database GUI
```

---

## AI model

Primary: **Ollama `mistral:latest`** — best quality/speed on this hardware.  
Fallback: llama-cpp-python with TinyLlama GGUF (~500 MB, auto-downloaded).  
Last resort: keyword-only mode (no generation, all features still work).

---

## Hardware requirements

**Laptop (runs the AI):**
- Python 3.10+
- Microphone + speakers (for voice commands and spoken output)
- 8 GB RAM minimum (16 GB recommended with mistral)
- Ollama installed and running locally
- Same WiFi network as the Pi

**Raspberry Pi (runs only `pi/pi_stream.py` — no ML):**
- Any Pi with a camera (Pi Zero 2 W upward is fine — it only captures and
  JPEG-encodes frames, no AI runs on it)
- USB webcam, or the official Pi Camera Module (CSI ribbon cable)
- Python 3.9+

*(If you'd rather skip the Pi entirely and use your laptop's own webcam,
see "Switching back to a local webcam" above.)*

---

## Modes explained

**Home** — people and hazards only; furniture ignored; slower YOLO cadence.  
**Travel** — full detection at every frame; short spoken alerts; highest alert sensitivity.  
**Outside-Safe** — triggered 360° scan; passive hazard watch for 30 s after scan.
