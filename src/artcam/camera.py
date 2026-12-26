"""Camera capture on a background QThread.

Frame sources are plain Python objects so tests can swap in a FakeCamera
(replays an image) without touching a real webcam.
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from typing import Protocol

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal


class FrameSource(Protocol):
    """A source may also have ``permission()``; see ``camera_permission``."""

    def open(self) -> bool: ...
    def read(self) -> np.ndarray | None: ...
    def release(self) -> None: ...


# AVAuthorizationStatus values, plus None where there is nothing to ask.
NOT_ASKED, RESTRICTED, DENIED, ALLOWED = 0, 1, 2, 3


def camera_permission() -> int | None:
    """macOS's answer to "may this app use the camera?", without opening it.

    None on other systems, or if macOS can't be asked; then just try to open it.
    """
    if sys.platform != "darwin":
        return None
    try:
        av = ctypes.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [ctypes.c_char_p]
        ask = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc))
        return ask(objc.objc_getClass(b"AVCaptureDevice"),
                   objc.sel_registerName(b"authorizationStatusForMediaType:"),
                   ctypes.c_void_p.in_dll(av, "AVMediaTypeVideo"))
    except (OSError, AttributeError, ValueError):
        return None


def _backend() -> int:
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    if sys.platform.startswith("win"):
        return cv2.CAP_MSMF
    return cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY


class OpenCVCamera:
    """cv2.VideoCapture wrapper (AVFoundation / MSMF / V4L2)."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        self.index, self.width, self.height = index, width, height
        self.cap: cv2.VideoCapture | None = None

    def permission(self) -> int | None:
        return camera_permission()

    def open(self) -> bool:
        cap = cv2.VideoCapture(self.index, _backend())
        if not cap.isOpened():
            cap.release()
            if self.permission() not in (None, ALLOWED):
                return False    # another backend would only repeat the same refusal
            cap = cv2.VideoCapture(self.index)  # let OpenCV pick a backend
        if not cap.isOpened():
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap = cap
        return True

    def read(self) -> np.ndarray | None:
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class FakeCamera:
    """Replays one image (with a tiny moving marker so frames differ)."""

    def __init__(self, image: np.ndarray | None = None, fps: float = 30.0,
                 path: str | None = None):
        if image is None and path:
            data = np.fromfile(path, dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"could not read image {path}")
        if image is None:
            image = demo_frame()
        self.image = image
        self.delay = 1.0 / fps
        self.n = 0

    def open(self) -> bool:
        return True

    def read(self) -> np.ndarray | None:
        time.sleep(self.delay)
        f = self.image.copy()
        x = (self.n * 4) % max(1, f.shape[1] - 8)
        f[:8, x:x + 8] = (0, 0, 255)
        self.n += 1
        return f

    def release(self) -> None:
        pass


def demo_frame(h: int = 480, w: int = 640) -> np.ndarray:
    """Colourful synthetic frame for demos and tests."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([
        (x * 255 / w), (y * 255 / h), ((x + y) * 127 / (w + h) + 64),
    ], axis=-1).astype(np.uint8)
    cv2.circle(img, (w // 2, h // 2), min(h, w) // 4, (255, 255, 255), 6)
    cv2.putText(img, "ArtCam", (w // 4, h // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX,
                1.6, (20, 20, 20), 3)
    return img


class CameraWorker(QThread):
    """Reads frames in a loop and emits the latest one.

    Consumers that are slow never build a backlog: the UI only gets a new
    frame signal after it has taken the previous one (see ``latest``), and the
    newest frame is always available via ``latest()``.
    """

    frame_ready = Signal(object)        # np.ndarray (BGR)
    error = Signal(str)
    waiting = Signal(str)               # macOS is asking the user for permission

    def __init__(self, source: FrameSource, open_timeout: float = 10.0, parent=None):
        super().__init__(parent)
        self.source = source
        self.open_timeout = open_timeout
        # Only a real camera needs permission, not a picture used as one.
        self.permission = getattr(source, "permission", lambda: None)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: np.ndarray | None = None
        self._pending = False          # a frame signal is in flight to the UI

    def latest(self) -> np.ndarray | None:
        with self._lock:
            self._pending = False
            return None if self._latest is None else self._latest.copy()

    def stop(self, timeout_ms: int = 3000) -> bool:
        """Ask the thread to finish. False if it is still busy after the wait."""
        self._stop.set()
        return self.wait(timeout_ms)

    def _open(self) -> bool:
        """Open the camera, retrying for ``open_timeout`` seconds.

        The first try makes macOS ask for permission. Each try prints several
        lines, so while the question is on screen we only check for the answer,
        and that wait doesn't count towards the timeout.
        """
        deadline = time.monotonic() + self.open_timeout
        while not self._stop.is_set():
            if self.permission() in (DENIED, RESTRICTED):
                return False
            if self.source.open():
                return True
            if self.permission() == NOT_ASKED:
                self.waiting.emit("Waiting for permission to use the camera. "
                                  "Choose Allow when macOS asks.")
                while self.permission() == NOT_ASKED:
                    if self._stop.wait(0.25):
                        return False
                deadline = time.monotonic() + self.open_timeout
                continue
            if time.monotonic() >= deadline or self._stop.wait(0.5):
                return False
        return False

    def run(self) -> None:
        if not self._open():
            if self._stop.is_set():
                return      # closed or switched away: nothing to report
            self.error.emit(
                "Could not open the camera. On macOS, allow your terminal app under "
                "System Settings > Privacy & Security > Camera, then restart ArtCam."
            )
            return
        misses = 0
        try:
            while not self._stop.is_set():
                frame = self.source.read()
                if frame is None:
                    misses += 1
                    if misses > 50:
                        self.error.emit("Camera stopped delivering frames.")
                        return
                    self._stop.wait(0.02)
                    continue
                misses = 0
                with self._lock:
                    self._latest = frame
                    send = not self._pending
                    self._pending = True
                if send:
                    self.frame_ready.emit(frame)
        finally:
            self.source.release()
