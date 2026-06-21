#!/usr/bin/env python3
"""
pi/pi_stream.py — Raspberry Pi camera streamer for the TK Navigator.

Runs ON THE PI. Captures frames from the Pi camera (Picamera2) or a USB
webcam (OpenCV/V4L2), JPEG-encodes them, and streams them over a plain
TCP socket to the laptop, which runs core/network_camera.py to receive
them and feed them into the existing detection pipeline.

    Pi (this script)  ──TCP, length-prefixed JPEG frames──>  Laptop

──────────────────────────────────────────────────────────────────────
WHY THIS WON'T BLOW UP THE PI'S RAM, EVEN ON SLOW/JITTERY WIFI
──────────────────────────────────────────────────────────────────────
The failure mode this is built to avoid: capture frames faster than you
can send them over a slow link, push every frame into a queue "to send
later", and watch that queue (and RAM) grow without bound until the Pi
swaps or gets OOM-killed.

This script structurally cannot do that, by design:

1. ONE-SLOT CAPTURE BUFFER (FrameSource). The capture thread keeps only
   the single most recent frame. It never appends to a list/queue — a
   new frame simply overwrites the old one. If nothing has consumed a
   frame yet, the old one is dropped instead of piling up.

2. THE SENDER NEVER QUEUES EITHER. The send loop asks FrameSource for
   "whatever is current right now", encodes it, sends it, and only
   *then* asks again. If the network was slow and five new frames
   arrived during that one send, those five were simply never queued —
   only the newest frame at the moment of asking gets sent next. There
   is no backlog data structure anywhere in this script.

3. ADAPTIVE QUALITY/RESOLUTION (AdaptiveEncoder). If sends are taking
   noticeably longer than the target frame interval (a sign the link
   can't keep up), JPEG quality — and if needed, the frame's pixel
   scale — step down automatically, so each frame is cheaper to send.
   When the link recovers, they step back up. This keeps real-time
   latency low under bandwidth pressure instead of falling behind.
   All of its internal state is a few scalars + a 10-item deque —
   O(1) memory, not a growing log.

4. BOUNDED, SELF-HEALING NETWORKING. socket.sendall() is used (handles
   partial sends without us building extra buffers). If the connection
   drops or the laptop app isn't up yet, we close the socket and retry
   with exponential backoff — no thread-per-attempt leak, no orphaned
   sockets.

Usage:
    python3 pi_stream.py --host 192.168.1.50 --port 8000

Run `python3 pi_stream.py --help` for all tunables (resolution, fps,
quality range, camera backend, etc).
"""

import argparse
import logging
import signal
import socket
import struct
import sys
import threading
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger("PiStream")

MAGIC      = b"TKFR"
VERSION    = 1
HEADER_FMT = "!4sBId"   # magic, version, payload length, sender timestamp


# ──────────────────────────────────────────────────────────────────────────
# Camera capture — single-slot, RAM-bounded
# ──────────────────────────────────────────────────────────────────────────
class FrameSource:
    """Captures frames in a background thread, at a paced target FPS,
    and exposes only the single latest one via .latest(). Never
    buffers a history of frames — by construction there is nothing
    here that can grow over time."""

    def __init__(self, backend: str, device: int, width: int, height: int, fps: int):
        self.backend = backend
        self.device  = device
        self.width   = width
        self.height  = height
        self.fps     = max(1, fps)

        self._lock   = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._stop   = threading.Event()
        self._cap    = None      # cv2.VideoCapture, if using opencv backend
        self._picam  = None      # Picamera2 instance, if using picamera2 backend
        self._thread: Optional[threading.Thread] = None

        self.frames_captured = 0
        self.frames_failed   = 0

    def start(self):
        opened = False
        if self.backend in ("auto", "picamera2"):
            opened = self._try_open_picamera2()
            if opened:
                self.backend = "picamera2"
        if not opened:
            self._open_opencv()
            self.backend = "opencv"

        self._thread = threading.Thread(target=self._loop, daemon=True, name="Capture")
        self._thread.start()
        log.info(f"[Capture] backend={self.backend} target={self.width}x{self.height}@{self.fps}fps")

    def _try_open_picamera2(self) -> bool:
        try:
            from picamera2 import Picamera2
        except ImportError:
            return False
        try:
            self._picam = Picamera2()
            cfg = self._picam.create_video_configuration(
                main={"size": (self.width, self.height), "format": "RGB888"}
            )
            self._picam.configure(cfg)
            self._picam.start()
            time.sleep(0.5)  # let auto-exposure settle
            return True
        except Exception as e:
            log.warning(f"[Capture] Picamera2 unavailable ({e}); falling back to OpenCV/V4L2.")
            self._picam = None
            return False

    def _open_opencv(self):
        self._cap = cv2.VideoCapture(self.device)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        # Ask the driver itself to keep only 1 frame of internal
        # backlog too (supported by many V4L2 drivers; harmless no-op
        # if a given driver ignores it).
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Could not open camera device index {self.device}. "
                f"Check `--device`, that the USB camera is plugged in, "
                f"or try `--backend picamera2` for the Pi camera module."
            )

    def _grab(self) -> Optional[np.ndarray]:
        if self._picam is not None:
            try:
                arr = self._picam.capture_array()
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            except Exception as e:
                log.warning(f"[Capture] picamera2 capture_array failed: {e}")
                return None
        ret, frame = self._cap.read()
        return frame if ret else None

    def _loop(self):
        interval = 1.0 / self.fps
        next_t = time.monotonic()
        while not self._stop.is_set():
            frame = self._grab()
            if frame is not None:
                with self._lock:
                    self._frame = frame           # overwrite, never append
                self.frames_captured += 1
            else:
                self.frames_failed += 1
                time.sleep(0.05)

            next_t += interval
            sleep_for = next_t - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                next_t = time.monotonic()  # capture is behind real time; resync cadence

    def latest(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._frame

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
        if self._picam is not None:
            try:
                self._picam.stop()
            except Exception:
                pass


# ──────────────────────────────────────────────────────────────────────────
# Adaptive JPEG encoder — keeps frame cost in line with link speed
# ──────────────────────────────────────────────────────────────────────────
class AdaptiveEncoder:
    """Tracks recent send durations (bounded deque, O(1) memory) and
    steps JPEG quality / pixel scale down when the link can't keep up
    with the target frame rate, back up when it can."""

    def __init__(self, quality_max: int, quality_min: int, scale_min: float, target_interval: float):
        self.quality      = quality_max
        self.quality_max  = quality_max
        self.quality_min  = quality_min
        self.scale        = 1.0
        self.scale_min    = scale_min
        self.target_interval = target_interval
        self._recent = deque(maxlen=10)

    def record(self, send_duration: float):
        self._recent.append(send_duration)
        if len(self._recent) < self._recent.maxlen:
            return
        avg = sum(self._recent) / len(self._recent)
        if avg > self.target_interval * 1.4:
            self._step_down()
        elif avg < self.target_interval * 0.7:
            self._step_up()

    def _step_down(self):
        if self.quality > self.quality_min:
            self.quality = max(self.quality_min, self.quality - 8)
        elif self.scale > self.scale_min:
            self.scale = max(self.scale_min, round(self.scale - 0.15, 2))
        self._recent.clear()

    def _step_up(self):
        if self.scale < 1.0:
            self.scale = min(1.0, round(self.scale + 0.1, 2))
        elif self.quality < self.quality_max:
            self.quality = min(self.quality_max, self.quality + 5)
        self._recent.clear()

    def encode(self, frame: np.ndarray) -> bytes:
        if self.scale < 0.99:
            frame = cv2.resize(
                frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA
            )
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return buf.tobytes()


# ──────────────────────────────────────────────────────────────────────────
# Networking — connects OUT to the laptop, auto-reconnects with backoff
# ──────────────────────────────────────────────────────────────────────────
def _connect(host: str, port: int, timeout: float) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    sock.connect((host, port))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.settimeout(None)  # blocking sends once connected
    return sock


def stream_loop(args, source: FrameSource, stop_evt: threading.Event):
    encoder = AdaptiveEncoder(
        quality_max=args.quality_max,
        quality_min=args.quality_min,
        scale_min=args.scale_min,
        target_interval=1.0 / args.fps,
    )
    backoff = 1.0
    sent_count = 0
    idle_polls = 0
    last_log = time.monotonic()

    while not stop_evt.is_set():
        sock = None
        try:
            log.info(f"[Net] Connecting to {args.host}:{args.port} …")
            sock = _connect(args.host, args.port, timeout=5.0)
            log.info("[Net] Connected.")
            backoff = 1.0

            while not stop_evt.is_set():
                frame = source.latest()
                if frame is None:
                    idle_polls += 1
                    time.sleep(0.01)
                    continue

                t0 = time.monotonic()
                payload = encoder.encode(frame)
                header = struct.pack(HEADER_FMT, MAGIC, VERSION, len(payload), time.time())
                sock.sendall(header)
                sock.sendall(payload)
                send_dt = time.monotonic() - t0
                encoder.record(send_dt)
                sent_count += 1

                if time.monotonic() - last_log > 5.0:
                    log.info(
                        f"[Net] sent={sent_count} captured={source.frames_captured} "
                        f"q={encoder.quality} scale={encoder.scale:.2f} "
                        f"last_send_ms={send_dt*1000:.0f} idle_polls={idle_polls}"
                    )
                    last_log = time.monotonic()

                # Pace to target fps -- avoids hammering a fast link
                # at an unbounded rate and keeps CPU/power use sane.
                spare = encoder.target_interval - send_dt
                if spare > 0:
                    time.sleep(spare)

        except (ConnectionRefusedError, ConnectionResetError, BrokenPipeError,
                socket.timeout, OSError) as e:
            log.warning(f"[Net] Connection lost/unavailable ({e}); retrying in {backoff:.1f}s …")
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

        if stop_evt.is_set():
            break
        time.sleep(backoff)
        backoff = min(backoff * 1.7, args.max_backoff)


def main():
    p = argparse.ArgumentParser(description="TK Navigator — Raspberry Pi camera streamer")
    p.add_argument("--host", required=True, help="Laptop IP address running NetworkCameraStream")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", type=int, default=0, help="OpenCV camera index for a USB webcam")
    p.add_argument("--backend", choices=["auto", "opencv", "picamera2"], default="auto",
                    help="auto tries the Pi camera module (Picamera2) first, then USB webcam")
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--quality-max", type=int, default=70, help="JPEG quality ceiling (1-95)")
    p.add_argument("--quality-min", type=int, default=30, help="JPEG quality floor under bandwidth pressure")
    p.add_argument("--scale-min", type=float, default=0.5, help="Smallest frame scale factor under heavy pressure")
    p.add_argument("--max-backoff", type=float, default=10.0, help="Max seconds between reconnect attempts")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="[%(levelname)s %(name)s] %(message)s",
    )

    source = FrameSource(args.backend, args.device, args.width, args.height, args.fps)
    source.start()

    stop_evt = threading.Event()

    def _shutdown(signum, frame):
        log.info("[Main] Shutdown signal received …")
        stop_evt.set()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        stream_loop(args, source, stop_evt)
    finally:
        source.stop()
        log.info("[Main] Stopped.")


if __name__ == "__main__":
    sys.exit(main() or 0)
