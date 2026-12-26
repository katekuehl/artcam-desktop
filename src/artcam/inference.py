"""InferenceWorker: runs Stylizer jobs off the UI thread."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QThread, Signal

from .stylize import Stylizer


@dataclass
class CaptureJob:
    job_id: int
    frame: np.ndarray
    style: str
    max_side: int | None


@dataclass
class PreviewJob:
    frame: np.ndarray
    style: str
    max_side: int


class InferenceWorker(QThread):
    """Capture jobs are queued and all run; preview jobs use a one-slot buffer
    so stale preview frames are dropped. Capture jobs take priority."""

    capture_done = Signal(int, object, object, str, float, str)  # id, orig, styl, style, secs, provider
    preview_done = Signal(object, str)                            # stylized frame, style
    failed = Signal(int, str)                                     # job id (-1 = preview), message
    status = Signal(str)

    def __init__(self, stylizer: Stylizer | None = None, parent=None):
        super().__init__(parent)
        self.stylizer = stylizer or Stylizer()
        self.stylizer.log = self._log  # route download/provider messages to the UI
        self._cv = threading.Condition()
        self._captures: deque[CaptureJob] = deque()
        self._preview: PreviewJob | None = None
        self._stop = False
        self._next_id = 1
        self.preview_busy = False

    def _log(self, msg: str) -> None:
        self.status.emit(msg)

    # -- called from the UI thread --------------------------------------------
    def submit_capture(self, frame: np.ndarray, style: str, max_side: int | None) -> int:
        with self._cv:
            jid = self._next_id
            self._next_id += 1
            self._captures.append(CaptureJob(jid, frame, style, max_side or None))
            self._cv.notify()
        return jid

    def submit_preview(self, frame: np.ndarray, style: str, max_side: int) -> None:
        with self._cv:
            self._preview = PreviewJob(frame, style, max_side)
            self._cv.notify()

    def stop(self, timeout_ms: int = 10000) -> bool:
        """Ask the thread to finish. False if it is still busy after the wait."""
        with self._cv:
            self._stop = True
            self._cv.notify()
        return self.wait(timeout_ms)

    # -- worker thread ----------------------------------------------------------
    def run(self) -> None:
        while True:
            with self._cv:
                while not self._stop and not self._captures and self._preview is None:
                    self._cv.wait()
                if self._stop:
                    return
                if self._captures:
                    job: CaptureJob | PreviewJob = self._captures.popleft()
                else:
                    job, self._preview = self._preview, None
                    self.preview_busy = True
            try:
                if isinstance(job, CaptureJob):
                    self.status.emit(f"Stylizing with {job.style}...")
                    t = time.perf_counter()
                    out = self.stylizer.run(job.frame, job.style, job.max_side)
                    self.capture_done.emit(job.job_id, job.frame, out, job.style,
                                           time.perf_counter() - t,
                                           self.stylizer.last_provider)
                else:
                    out = self.stylizer.run(job.frame, job.style, job.max_side)
                    self.preview_done.emit(out, job.style)
            except Exception as e:  # noqa: BLE001
                self.failed.emit(job.job_id if isinstance(job, CaptureJob) else -1, str(e))
            finally:
                if isinstance(job, PreviewJob):
                    self.preview_busy = False
