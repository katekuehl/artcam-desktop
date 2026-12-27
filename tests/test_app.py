"""What the user sees in the window: controls, messages and command-line options."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading

import cv2
import numpy as np
import pytest

pytest.importorskip("PySide6")

from artcam import app as app_mod
from artcam import models, settings
from artcam.app import MainWindow
from artcam.camera import FakeCamera, demo_frame
from artcam.stylize import Stylizer

pytestmark = pytest.mark.gui


class StubStylizer(Stylizer):
    """Instant "style" (inverted colours), or an error when ``fail`` is set."""

    def __init__(self):
        super().__init__(providers=["CPUExecutionProvider"], auto_download=False)
        self.fail = ""
        self.calls = []

    def run(self, bgr, style, max_side=512, keep_size=True):
        self.calls.append((style, max_side))
        if self.fail:
            raise RuntimeError(self.fail)
        self.last_provider = "CPUExecutionProvider"
        return 255 - bgr


class DeadCamera(FakeCamera):
    """Delivers ``good`` frames, then nothing, like an unplugged webcam."""

    def __init__(self, good=0):
        super().__init__(demo_frame(48, 64), fps=500)
        self.good = good

    def read(self):
        self.good -= 1
        return super().read() if self.good >= 0 else None


@pytest.fixture
def popups(monkeypatch):
    shown = []
    monkeypatch.setattr(app_mod.QMessageBox, "warning", lambda parent, title, text: shown.append(text))
    return shown


@pytest.fixture
def make_window(qapp, tmp_path, monkeypatch, popups):
    monkeypatch.setenv("ARTCAM_CONFIG_DIR", str(tmp_path / "cfg"))
    windows = []

    def make(factory=None, **cfg):
        win = MainWindow(
            source_factory=factory or (lambda i: FakeCamera(demo_frame(48, 64), fps=200)),
            stylizer=StubStylizer(),
            cfg=settings.Settings(output_dir=str(tmp_path / "out"), **cfg))
        windows.append(win)
        win.show()
        return win

    yield make
    for w in windows:
        w.shutdown()
        w.close()


def has_frame(win):
    return lambda: win.camera is not None and win.camera.latest() is not None


def test_controls_reach_the_stylizer_and_are_remembered(make_window, wait_until):
    win = make_window()
    assert wait_until(has_frame(win))
    win.style_box.setCurrentIndex(win.style_box.findData("scream"))
    win.size_box.setCurrentIndex(win.size_box.findData(0))      # full resolution
    win.capture()
    assert wait_until(lambda: win.last_stylized is not None)
    assert win.infer.stylizer.calls == [("scream", None)]
    assert "The Scream" in win.statusBar().currentMessage()
    saved = settings.load()
    assert (saved.style, saved.capture_max_side) == ("scream", 0)


def test_every_style_is_listed_with_its_artwork(make_window):
    win = make_window()
    keys = [win.style_box.itemData(i) for i in range(win.style_box.count())]
    assert keys == list(models.STYLES)
    tip = win.style_box.itemData(0, app_mod.Qt.ItemDataRole.ToolTipRole)
    assert "van Gogh" in tip


def test_switching_camera(make_window, wait_until):
    opened = []

    def factory(index):
        opened.append(index)
        return FakeCamera(demo_frame(48, 64), fps=200)
    win = make_window(factory)
    first = win.camera
    win.cam_spin.setValue(3)
    assert opened == [0, 3]
    assert first.isFinished() and win.camera is not first
    assert wait_until(has_frame(win))
    assert settings.load().camera_index == 3


def test_choosing_a_folder(make_window, tmp_path, monkeypatch):
    win = make_window()
    before = win.cfg.output_dir
    monkeypatch.setattr(app_mod.QFileDialog, "getExistingDirectory", lambda *a: "")
    win.choose_folder()                                         # cancelled
    assert win.cfg.output_dir == before
    monkeypatch.setattr(app_mod.QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path))
    win.choose_folder()
    assert settings.load().output_dir == str(tmp_path)
    assert str(tmp_path) in win.folder_label.text()


def test_unwritable_settings_do_not_break_the_app(make_window, monkeypatch):
    def refuse(cfg):
        raise PermissionError("read-only")
    monkeypatch.setattr(settings, "save", refuse)
    win = make_window()
    win.live_box.setChecked(True)
    assert win.cfg.live_stylize


def test_nothing_to_save_or_capture_yet(make_window):
    win = make_window(lambda i: DeadCamera())
    assert win.save() is None
    assert not win.save_btn.isEnabled()
    assert win.capture() is None
    assert win.statusBar().currentMessage() == "No camera frame yet."


# -- switching style -----------------------------------------------------------

class SlowStylizer(StubStylizer):
    """Holds back one style until ``release`` is set, like a model that loads slowly."""

    def __init__(self, slow):
        super().__init__()
        self.slow, self.started, self.release = slow, threading.Event(), threading.Event()

    def run(self, bgr, style, max_side=512, keep_size=True):
        if style == self.slow:
            self.started.set()
            self.release.wait(20)
        return super().run(bgr, style, max_side, keep_size)


def pick(win, style):
    win.style_box.setCurrentIndex(win.style_box.findData(style))


def record_preview(win, monkeypatch):
    """Note whether each picture shown is painted (inverted) or plain camera."""
    shown = []
    plain = demo_frame(48, 64)[20:, 20:]
    real = win.preview.set_image

    def set_image(img):
        if img is not None:
            shown.append("plain" if np.array_equal(img[20:, 20:], plain) else "painted")
        real(img)
    monkeypatch.setattr(win.preview, "set_image", set_image)
    return shown


def test_live_preview_drops_the_old_style_at_once(make_window, wait_until, monkeypatch):
    win = make_window(live_stylize=True, style="scream")
    shown = record_preview(win, monkeypatch)
    assert wait_until(lambda: "painted" in shown)
    slow = win.infer.stylizer = SlowStylizer("great-wave")
    pick(win, "great-wave")
    assert "Great Wave" in win.statusBar().currentMessage()
    assert wait_until(slow.started.is_set)
    shown.clear()
    assert wait_until(lambda: len(shown) >= 5)
    assert set(shown) == {"plain"}              # the camera, not The Scream
    slow.release.set()
    assert wait_until(lambda: "painted" in shown)


def test_a_late_preview_in_the_old_style_is_not_shown(make_window, wait_until, monkeypatch):
    win = make_window(live_stylize=True, style="scream")
    slow = win.infer.stylizer = SlowStylizer("scream")
    assert wait_until(slow.started.is_set)
    pick(win, "great-wave")
    done = []
    win.infer.preview_done.connect(lambda _img, style: done.append((style, win._preview_style)))
    slow.release.set()
    assert wait_until(lambda: any(style == "great-wave" for style, _ in done))
    assert ("scream", "scream") not in done


def test_capture_right_after_switching_uses_the_new_style(make_window, wait_until):
    win = make_window(live_stylize=True, style="scream")
    slow = win.infer.stylizer = SlowStylizer("scream")
    assert wait_until(has_frame(win)) and wait_until(slow.started.is_set)
    pick(win, "great-wave")
    win.capture()
    assert "Great Wave" in win.after.text()
    slow.release.set()
    assert wait_until(lambda: win.last_stylized is not None)
    assert win.last_style == "great-wave"
    assert win.after_title.text() == "After: Great Wave"
    pick(win, "scream")
    assert win.after_title.text() == "After: Great Wave"    # still says what the picture is


# -- when things go wrong ------------------------------------------------------

class StuckCamera(FakeCamera):
    """Blocks while opening, like a camera waiting on the system."""

    def __init__(self, release):
        super().__init__(demo_frame(48, 64))
        self.release_open = release

    def open(self):
        self.release_open.wait(20)
        return False


def test_a_stuck_camera_is_kept_until_it_finishes(make_window, wait_until, monkeypatch):
    real_stop = app_mod.CameraWorker.stop
    monkeypatch.setattr(app_mod.CameraWorker, "stop", lambda self: real_stop(self, 50))
    release = threading.Event()
    win = make_window(lambda i: StuckCamera(release) if i == 0 else FakeCamera(demo_frame(48, 64), fps=200))
    win.cam_spin.setValue(1)
    assert len(app_mod._finishing) == 1         # not deleted while it is running
    assert wait_until(has_frame(win))           # and the new camera works meanwhile
    release.set()
    assert wait_until(lambda: not app_mod._finishing)


def test_quitting_with_a_stuck_camera_does_not_crash(tmp_path):
    script = textwrap.dedent("""
        import sys, threading
        from PySide6.QtCore import QTimer
        from artcam import app, camera
        class Stuck(camera.FakeCamera):
            def __init__(self, index): super().__init__()
            def open(self): threading.Event().wait(60)
        app.OpenCVCamera = Stuck
        real = app.CameraWorker.stop
        app.CameraWorker.stop = lambda self: real(self, 100)
        window = app.MainWindow
        class Window(window):
            def show(self):
                super().show()
                QTimer.singleShot(200, self.close)
        app.MainWindow = Window
        sys.exit(app.main([]))
    """)
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=50, check=False,
                       env={**os.environ, "ARTCAM_CONFIG_DIR": str(tmp_path),
                            "QT_QPA_PLATFORM": "offscreen"})
    assert r.returncode == 0, r.stderr
    assert "Destroyed while thread" not in r.stderr


def test_window_says_when_it_waits_for_permission(make_window, wait_until):
    win = make_window()
    win.camera.waiting.emit("Choose Allow")
    assert win.preview.text() == "Choose Allow"


def test_capture_failure_is_shown_and_recoverable(make_window, wait_until, popups):
    win = make_window()
    assert wait_until(has_frame(win))
    win.infer.stylizer.fail = "out of memory"
    win.capture()
    assert not win.capture_btn.isEnabled()
    assert wait_until(lambda: popups)
    assert "out of memory" in popups[0]
    assert win.after.text() == "Failed"
    assert win.capture_btn.isEnabled() and not win.save_btn.isEnabled()

    win.infer.stylizer.fail = ""
    win.capture()
    assert wait_until(lambda: win.last_stylized is not None)


def test_preview_failure_does_not_open_popups(make_window, wait_until, popups):
    win = make_window()
    win.infer.stylizer.fail = "bad preview"
    win.live_box.setChecked(True)
    assert wait_until(lambda: "bad preview" in win.statusBar().currentMessage())
    assert popups == []


def test_unplugged_camera_message_and_no_stale_capture(make_window, wait_until):
    win = make_window(lambda i: DeadCamera(good=5))
    assert wait_until(lambda: "stopped delivering" in win.preview.text())
    # The last frame from the dead camera must not be captured as if it were live.
    assert win.capture() is None
    # Picking a camera again starts it.
    win.source_factory = lambda i: FakeCamera(demo_frame(48, 64), fps=200)
    win.cam_spin.setValue(1)
    assert wait_until(has_frame(win))


def test_message_when_camera_cannot_open(make_window, wait_until, monkeypatch):
    class Locked(FakeCamera):
        def open(self):
            return False
    real = app_mod.CameraWorker
    monkeypatch.setattr(app_mod, "CameraWorker", lambda source: real(source, open_timeout=0.1))
    win = make_window(lambda i: Locked())
    assert wait_until(lambda: "Privacy & Security" in win.preview.text())


def test_late_error_from_the_previous_camera_is_ignored(make_window, wait_until):
    win = make_window()
    old = win.camera
    win.cam_spin.setValue(1)
    old.error.emit("old camera stopped")
    assert wait_until(has_frame(win))
    assert "old camera" not in win.statusBar().currentMessage()


# -- command line --------------------------------------------------------------

@pytest.fixture
def run_main(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("ARTCAM_CONFIG_DIR", str(tmp_path / "cfg"))
    opened, windows = [], []

    class Camera(FakeCamera):
        def __init__(self, index):
            super().__init__(demo_frame(48, 64))
            opened.append(index)

    class Window(MainWindow):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            windows.append(self)
    monkeypatch.setattr(app_mod, "OpenCVCamera", Camera)
    monkeypatch.setattr(app_mod, "MainWindow", Window)
    monkeypatch.setattr(app_mod.QApplication, "exec", lambda *a: 0)

    def run(*argv):
        assert app_mod.main(list(argv)) == 0
        return windows[-1], opened
    yield run
    for w in windows:
        w.shutdown()
        w.close()


def test_main_defaults_to_the_saved_camera(run_main):
    settings.save(settings.Settings(camera_index=2))
    _, opened = run_main()
    assert opened == [2]


def test_main_camera_and_provider_options(run_main):
    win, opened = run_main("--camera", "4", "--provider", "cpu")
    assert opened == [4]
    assert win.infer.stylizer.providers == ["CPUExecutionProvider"]


def test_main_image_option(run_main, wait_until, tmp_path):
    p = tmp_path / "photo.png"
    p.write_bytes(cv2.imencode(".png", np.full((40, 50, 3), 90, np.uint8))[1].tobytes())
    win, opened = run_main("--image", str(p))
    assert wait_until(has_frame(win))
    assert win.camera.latest().shape == (40, 50, 3)
    assert opened == []


def test_main_help():
    with pytest.raises(SystemExit) as e:
        app_mod.main(["--help"])
    assert e.value.code == 0
