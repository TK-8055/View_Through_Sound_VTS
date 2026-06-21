"""
core/network_camera.py — Receives a live JPEG video stream from the
Raspberry Pi (see pi/pi_stream.py) over a plain TCP socket, and exposes
it through the same minimal interface this codebase already uses for
cv2.VideoCapture: .read(), .set(), .isOpened(), .release().

Because only `.read()`, `.set()`, `.isOpened()` and `.release()` are
called anywhere in this project (navigation.py, scan.py, actions.py),
NetworkCameraStream is a true drop-in replacement — nothing else needs
to change to switch between a local webcam and the Pi stream.

──────────────────────────────────────────────────────────────────────
RAM-SAFETY DESIGN (this is the part that matters on a long-running,
possibly low-bandwidth WiFi link)
──────────────────────────────────────────────────────────────────────
1. SINGLE-SLOT BUFFER, NOT A QUEUE.
   The receiver thread decodes each incoming frame and stores it in one
   variable (`self._latest_frame`), overwriting whatever was there
   before. If the laptop's processing loop (YOLO/MiDaS/etc.) is slower
   than the incoming frame rate, frames are simply skipped — they are
   never appended to a list/queue.Queue(). Memory usage for buffered
   video data is therefore O(1): always exactly one frame, regardless
   of how far behind processing falls or how long the app runs.

2. BOUNDED, EXACT-SIZE READS.
   Every frame is preceded by a fixed 17-byte header containing a magic
   number and an explicit payload length. We always read exactly that
   many bytes (recv_exact) — never call sock.recv() in a way that could
   silently accumulate partial frames in ad-hoc buffers.

3. HARD CAP ON CLAIMED FRAME SIZE.
   The length field in the header is untrusted input. Before allocating
   a receive buffer for it we check it against MAX_FRAME_BYTES. A
   corrupted header (or anything that isn't actually our protocol) is
   rejected immediately instead of trying to allocate gigabytes.

4. NO THREAD/SOCKET LEAKS ACROSS RECONNECTS.
   If the Pi disconnects (WiFi drop, reboot, restart of pi_stream.py),
   the receiver thread closes its socket, clears the "connected" flag,
   and loops back to accept() — it does not spawn a new thread per
   reconnect, and no per-connection buffers survive the old connection.

5. STALENESS DETECTION.
   If no new frame has arrived within `stale_after` seconds, .read()
   reports ret=False instead of replaying an old frame forever — the
   rest of the app already treats ret=False as "no frame this tick"
   (see navigation.py's main loop), so the UI will show a frozen frame
   briefly and detection naturally pauses rather than hallucinating on
   stale data.
"""

import logging
import socket
import struct
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger("TK.netcam")

# ── Wire protocol ──────────────────────────────────────────────────────────
# 4s = magic, B = version, I = payload length (uint32), d = sender timestamp
MAGIC       = b"TKFR"
VERSION     = 1
HEADER_FMT  = "!4sBId"
HEADER_SIZE = struct.calcsize(HEADER_FMT)

# Sanity ceiling for a single JPEG frame. A 320x240 / 640x480 JPEG at
# reasonable quality is tens of KB; 3 MB is generous headroom while
# still protecting against a corrupted/garbage length field trying to
# make us allocate something huge.
MAX_FRAME_BYTES = 3 * 1024 * 1024


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly n bytes or raise. Uses recv_into with a single
    preallocated buffer — no growing list of chunks."""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(view[got:], n - got)
        if chunk == 0:
            raise ConnectionError("socket closed by peer")
        got += chunk
    return bytes(buf)


class NetworkCameraStream:
    """Drop-in replacement for cv2.VideoCapture backed by a TCP stream
    from the Raspberry Pi. See module docstring for the RAM-safety
    design — only ever one frame is buffered, ever."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8000,
        recv_timeout: float = 5.0,
        accept_timeout: float = 1.0,
        stale_after: float = 2.0,
    ):
        self._recv_timeout = recv_timeout
        self._stale_after  = stale_after

        self._lock          = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_mono   = 0.0
        self._frame_event   = threading.Event()
        self._connected     = threading.Event()
        self._closing       = threading.Event()

        self.frames_received        = 0
        self.frames_dropped_corrupt = 0
        self.last_sender_ts         = 0.0

        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((host, port))
        self._server_sock.listen(1)
        self._server_sock.settimeout(accept_timeout)

        self._opened = True
        self._thread = threading.Thread(
            target=self._accept_loop, daemon=True, name="NetCamAccept"
        )
        self._thread.start()
        log.info(f"[NetCam] Listening for Pi stream on {host}:{port} …")

    # ── cv2.VideoCapture-compatible API ────────────────────────────────────
    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop, value):
        # Resolution/FPS are controlled on the Pi side (pi_stream.py
        # --width/--height/--fps). Nothing to configure here; accept the
        # call silently so existing code (cap.set(...)) keeps working.
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Mirrors cv2.VideoCapture.read() -> (ret, frame). Blocks
        briefly for a new frame, returns the latest one available, or
        (False, None) if nothing fresh has arrived recently."""
        self._frame_event.wait(timeout=0.5)
        self._frame_event.clear()
        with self._lock:
            frame = self._latest_frame
            age   = (time.monotonic() - self._latest_mono) if frame is not None else None
        if frame is None or (age is not None and age > self._stale_after):
            return False, None
        return True, frame

    def release(self):
        self._closing.set()
        self._opened = False
        try:
            self._server_sock.close()
        except OSError:
            pass

    def is_connected(self) -> bool:
        """Extra (non-cv2) helper: is a Pi currently connected?"""
        return self._connected.is_set()

    # ── Internal ────────────────────────────────────────────────────────────
    def _accept_loop(self):
        while not self._closing.is_set():
            try:
                conn, addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break  # socket closed during shutdown

            log.info(f"[NetCam] Pi connected from {addr}")
            self._connected.set()
            conn.settimeout(self._recv_timeout)
            try:
                self._read_stream(conn)
            except (ConnectionError, socket.timeout, OSError, struct.error) as e:
                log.warning(f"[NetCam] Stream from {addr} ended: {e}")
            finally:
                self._connected.clear()
                try:
                    conn.close()
                except OSError:
                    pass
            # Loop back to accept() — ready for the Pi to reconnect.
            # No leftover buffers/threads from the old connection.

    def _read_stream(self, conn: socket.socket):
        while not self._closing.is_set():
            header = _recv_exact(conn, HEADER_SIZE)
            magic, version, length, sender_ts = struct.unpack(HEADER_FMT, header)

            if magic != MAGIC:
                raise ConnectionError("bad magic byte — stream desynced, dropping connection")
            if length <= 0 or length > MAX_FRAME_BYTES:
                # Never allocate a buffer based on an untrusted length.
                raise ConnectionError(f"rejected implausible frame length {length}")

            payload = _recv_exact(conn, length)
            frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)

            if frame is None:
                self.frames_dropped_corrupt += 1
                continue

            with self._lock:
                self._latest_frame = frame      # overwrite — never appended
                self._latest_mono  = time.monotonic()
            self._frame_event.set()
            self.frames_received += 1
            self.last_sender_ts = sender_ts
