"""Headless smoke test: start the window with a FakeCamera, capture, save.

Runs with QT_QPA_PLATFORM=offscreen (set in conftest). Uses the
bundled default style.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from artcam import models, settings  # noqa: E402
from artcam.camera import CameraWorker, FakeCamera, demo_frame  # noqa: E402
from artcam.stylize import Stylizer  # noqa: E402

pytestmark = pytest.mark.gui


def make_stylizer():
    return Stylizer(providers=["CPUExecutionProvider"], auto_download=False), models.DEFAULT_STYLE


def test_camera_worker_with_fake_camera(qapp, wait_until):
    w = CameraWorker(FakeCamera(demo_frame(60, 80), fps=200))
    got = []
    w.frame_ready.connect(lambda f: got.append(w.latest()))
    w.start()
    assert wait_until(lambda: len(got) >= 3, 10)
    w.stop()
    assert got[-1].shape == (60, 80, 3)


def test_camera_worker_open_failure(qapp, wait_until):
    class Broken:
        def open(self): return False
        def read(self): return None
        def release(self): pass
    w = CameraWorker(Broken(), open_timeout=0.2)
    errs = []
    w.error.connect(errs.append)
    w.start()
    assert wait_until(lambda: errs, 5)
    w.stop()
    assert "Privacy & Security" in errs[0]


def test_window_capture_and_save(qapp, wait_until, tmp_path):
    from artcam.app import MainWindow

    stylizer, style = make_stylizer()
    cfg = settings.Settings(output_dir=str(tmp_path / "out"), style=style, capture_max_side=512)
    win = MainWindow(source_factory=lambda i: FakeCamera(demo_frame(240, 320), fps=60),
                     stylizer=stylizer, cfg=cfg, persist=False)
    try:
        win.show()
        assert wait_until(lambda: win.camera and win.camera.latest() is not None, 10)
        jid = win.capture()
        assert jid is not None
        assert wait_until(lambda: win.last_stylized is not None, 60), win.statusBar().currentMessage()
        assert win.last_stylized.shape == (240, 320, 3)
        assert win.save_btn.isEnabled()
        o, s = win.save()
        assert o.exists() and s.exists()
        assert s.name.endswith(f"_{style}.png")

        # live stylize toggle produces preview frames
        frames = []
        win.infer.preview_done.connect(lambda f, st: frames.append(f))
        win.live_box.setChecked(True)
        assert wait_until(lambda: len(frames) >= 2, 60)
        assert frames[-1].shape == (240, 320, 3)
        win.live_box.setChecked(False)
    finally:
        win.shutdown()
        win.close()
