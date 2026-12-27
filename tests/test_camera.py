"""Camera code, using a scripted stand-in for cv2.VideoCapture."""

from __future__ import annotations

import sys
from typing import ClassVar

import cv2
import numpy as np
import pytest

from artcam import camera
from artcam.camera import CameraWorker, FakeCamera, OpenCVCamera, demo_frame

FRAME = demo_frame(48, 64)


class FakeCapture:
    """Stands in for cv2.VideoCapture. ``working`` lists the backends that open
    (None means "let OpenCV pick"); ``frames`` is what read() hands out."""

    working: ClassVar[set] = {None}
    frames: ClassVar[list] = [FRAME]
    made: ClassVar[list] = []

    def __init__(self, index, backend=None):
        self.index, self.backend = index, backend
        self.props, self.released, self.queue = {}, False, list(self.frames)
        self.made.append(self)

    def isOpened(self):
        return self.backend in self.working

    def set(self, prop, value):
        self.props[prop] = value

    def read(self):
        frame = self.queue.pop(0) if self.queue else None
        return frame is not None, frame

    def release(self):
        self.released = True


@pytest.fixture
def capture(monkeypatch):
    class Capture(FakeCapture):
        working, frames, made = {camera._backend()}, [FRAME], []
    monkeypatch.setattr(camera, "camera_permission", lambda: None)   # don't ask the real Mac
    monkeypatch.setattr(camera.cv2, "VideoCapture", Capture)
    return Capture


@pytest.mark.parametrize("platform,backend", [
    ("darwin", cv2.CAP_AVFOUNDATION), ("win32", cv2.CAP_MSMF),
    ("linux", cv2.CAP_V4L2), ("freebsd14", cv2.CAP_ANY)])
def test_backend_per_platform(monkeypatch, platform, backend):
    monkeypatch.setattr(camera.sys, "platform", platform)
    assert camera._backend() == backend


def test_opens_reads_and_releases(capture):
    cam = OpenCVCamera(2, 640, 360)
    assert cam.read() is None                      # not open yet
    assert cam.open()
    (cap,) = capture.made
    assert cap.index == 2
    assert cap.props == {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 360}
    assert np.array_equal(cam.read(), FRAME)
    assert cam.read() is None                      # read failure is not an exception
    cam.release()
    cam.release()                                  # safe to call twice
    assert cap.released and cam.read() is None


def test_falls_back_to_any_backend(capture):
    capture.working = {None}
    cam = OpenCVCamera(0)
    assert cam.open()
    first, second = capture.made
    assert first.released and second.backend is None and cam.cap is second


def test_reports_failure_when_no_backend_opens(capture):
    capture.working = set()
    cam = OpenCVCamera(0)
    assert not cam.open()
    assert cam.cap is None and cam.read() is None


def test_a_refused_camera_is_only_tried_once(capture, monkeypatch):
    capture.working = set()
    monkeypatch.setattr(camera, "camera_permission", lambda: camera.NOT_ASKED)
    assert not OpenCVCamera(0).open()
    assert len(capture.made) == 1


def test_permission_is_only_asked_on_macos(monkeypatch):
    monkeypatch.setattr(camera.sys, "platform", "linux")
    assert camera.camera_permission() is None


@pytest.mark.skipif(sys.platform != "darwin", reason="asks macOS itself")
def test_permission_from_macos():
    assert camera.camera_permission() in (
        camera.NOT_ASKED, camera.RESTRICTED, camera.DENIED, camera.ALLOWED)


def test_fake_camera_loads_a_file(tmp_path):
    p = tmp_path / "photo é.png"
    p.write_bytes(cv2.imencode(".png", FRAME)[1].tobytes())
    cam = FakeCamera(path=str(p), fps=1000)
    assert cam.open() and cam.read().shape == FRAME.shape
    p.write_text("not an image")
    with pytest.raises(ValueError, match="could not read image"):
        FakeCamera(path=str(p))


# -- the camera thread ---------------------------------------------------------

@pytest.mark.gui
def test_worker_delivers_frames_from_the_real_camera_class(qapp, wait_until, capture):
    capture.frames = [FRAME] * 100_000
    w = CameraWorker(OpenCVCamera(0))
    got = []
    w.frame_ready.connect(lambda f: got.append(w.latest()))
    w.start()
    assert wait_until(lambda: len(got) >= 3)
    w.stop()
    assert np.array_equal(got[0], FRAME)
    assert capture.made[0].released


@pytest.mark.gui
def test_worker_reports_a_camera_that_drops_out(qapp, wait_until, capture):
    capture.frames = [FRAME] * 3
    w = CameraWorker(OpenCVCamera(0))
    errors = []
    w.error.connect(errors.append)
    w.start()
    assert wait_until(lambda: errors)
    assert "stopped delivering" in errors[0]
    assert w.wait(3000)
    assert capture.made[0].released


@pytest.mark.gui
def test_worker_survives_a_brief_glitch(qapp, wait_until, capture):
    capture.frames = [FRAME, None, None, FRAME * 0 + 7] + [FRAME * 0 + 7] * 100_000
    w = CameraWorker(OpenCVCamera(0))
    errors = []
    w.error.connect(errors.append)
    w.start()
    assert wait_until(lambda: (f := w.latest()) is not None and (f == 7).all())
    w.stop()
    assert errors == []


# -- permission ------------------------------------------------------------------

class CountingCamera(FakeCamera):
    """Opens only once permission is given, and counts the tries."""

    def __init__(self, answer):
        super().__init__(FRAME, fps=500)
        self.answer, self.tries = answer, 0

    def permission(self):
        return self.answer["now"]

    def open(self):
        self.tries += 1
        return self.answer["now"] == camera.ALLOWED


@pytest.mark.gui
def test_worker_waits_quietly_for_permission(qapp, wait_until):
    answer = {"now": camera.NOT_ASKED}
    cam = CountingCamera(answer)
    w = CameraWorker(cam, open_timeout=0.2)
    messages, errors = [], []
    w.waiting.connect(messages.append)
    w.error.connect(errors.append)
    w.start()
    assert wait_until(lambda: messages)
    assert not wait_until(lambda: errors, 1.0)      # longer than open_timeout
    assert cam.tries == 1 and len(messages) == 1    # one question, no flood
    answer["now"] = camera.ALLOWED
    assert wait_until(lambda: w.latest() is not None)
    assert w.stop() and cam.tries == 2 and errors == []


@pytest.mark.gui
def test_worker_reports_denied_permission_without_opening(qapp, wait_until):
    cam = CountingCamera({"now": camera.DENIED})
    w = CameraWorker(cam)
    errors = []
    w.error.connect(errors.append)
    w.start()
    assert wait_until(lambda: errors, 5)
    assert "Privacy & Security" in errors[0] and cam.tries == 0
    assert w.stop()


@pytest.mark.gui
def test_a_picture_needs_no_camera_permission(qapp, wait_until, monkeypatch):
    monkeypatch.setattr(camera, "camera_permission", lambda: camera.DENIED)
    w = CameraWorker(FakeCamera(FRAME, fps=500))
    w.start()
    assert wait_until(lambda: w.latest() is not None)
    assert w.stop()


@pytest.mark.gui
def test_worker_stops_while_waiting_for_permission(qapp, wait_until):
    w = CameraWorker(CountingCamera({"now": camera.NOT_ASKED}))
    messages, errors = [], []
    w.waiting.connect(messages.append)
    w.error.connect(errors.append)
    w.start()
    assert wait_until(lambda: messages)
    assert w.stop()
    assert not wait_until(lambda: errors, 0.2)
