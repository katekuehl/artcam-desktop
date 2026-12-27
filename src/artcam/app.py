"""ArtCam main window (PySide6)."""

from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Slot
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import models, storage
from . import settings as settings_mod
from .camera import CameraWorker, FakeCamera, FrameSource, OpenCVCamera
from .inference import InferenceWorker
from .stylize import Stylizer

CAPTURE_SIZES = [("512 px", 512), ("768 px", 768), ("1024 px", 1024),
                 ("1080 px", 1080), ("Full", 0)]

# Threads that were asked to stop but were still busy, such as a camera that is
# slow to open. Qt ends the program if a running thread object is deleted, so
# they are kept here until they finish.
_finishing: set[QThread] = set()


def _keep_until_finished(thread: QThread) -> None:
    _finishing.add(thread)
    thread.finished.connect(lambda: _finishing.discard(thread))
    if thread.isFinished():     # it finished just before we started listening
        _finishing.discard(thread)


def bgr_to_pixmap(bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(img.copy())


class ImageLabel(QLabel):
    """QLabel that keeps a pixmap scaled to fit, preserving aspect ratio."""

    def __init__(self, placeholder: str = "", parent=None):
        super().__init__(placeholder, parent)
        self._pix: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(160, 120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background:#111; color:#aaa;")

    def set_image(self, bgr: np.ndarray | None) -> None:
        self._pix = None if bgr is None else bgr_to_pixmap(bgr)
        self._rescale()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._rescale()

    def _rescale(self) -> None:
        if self._pix is None:
            self.setPixmap(QPixmap())
            return
        self.setPixmap(self._pix.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                        Qt.TransformationMode.SmoothTransformation))


class MainWindow(QMainWindow):
    def __init__(self, source_factory=None, stylizer: Stylizer | None = None,
                 cfg: settings_mod.Settings | None = None, persist: bool = True):
        super().__init__()
        self.setWindowTitle("ArtCam")
        self.resize(1100, 760)
        self.cfg = cfg or settings_mod.load()
        self.persist = persist
        self.source_factory = source_factory or (lambda idx: OpenCVCamera(idx))
        self.camera: CameraWorker | None = None
        self.last_original: np.ndarray | None = None
        self.last_stylized: np.ndarray | None = None
        self.last_style: str = ""
        self.last_saved: tuple[Path, Path] | None = None
        self.pending_capture: int | None = None
        self._preview_style: str = ""       # style of the live picture on screen
        self._shut_down = False

        self.infer = InferenceWorker(stylizer)
        self.infer.capture_done.connect(self.on_capture_done)
        self.infer.preview_done.connect(self.on_preview_done)
        self.infer.failed.connect(self.on_failed)
        self.infer.status.connect(self.statusBar().showMessage)
        self.infer.start()

        self._build_ui()
        self.start_camera(self.cfg.camera_index)

    # -- UI ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.preview = ImageLabel("Starting camera...")
        self.before = ImageLabel("Before")
        self.after = ImageLabel("After")

        self.style_box = QComboBox()
        for key, spec in models.STYLES.items():
            self.style_box.addItem(spec.label, key)
            self.style_box.setItemData(self.style_box.count() - 1, spec.artwork,
                                       Qt.ItemDataRole.ToolTipRole)
        i = self.style_box.findData(self.cfg.style)
        self.style_box.setCurrentIndex(max(0, i))
        self.style_box.currentIndexChanged.connect(self._style_changed)

        self.size_box = QComboBox()
        for label, v in CAPTURE_SIZES:
            self.size_box.addItem(label, v)
        j = self.size_box.findData(self.cfg.capture_max_side)
        self.size_box.setCurrentIndex(j if j >= 0 else 2)
        self.size_box.currentIndexChanged.connect(self._size_changed)

        self.live_box = QCheckBox("Live stylize (low-res)")
        self.live_box.setChecked(self.cfg.live_stylize)
        self.live_box.toggled.connect(self._live_toggled)

        self.cam_spin = QSpinBox()
        self.cam_spin.setRange(0, 9)
        self.cam_spin.setValue(self.cfg.camera_index)
        self.cam_spin.setToolTip("Camera device index")
        self.cam_spin.valueChanged.connect(self._camera_changed)

        self.capture_btn = QPushButton("Capture  (Space)")
        self.capture_btn.clicked.connect(self.capture)
        self.save_btn = QPushButton("Save")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save)
        self.folder_btn = QPushButton("Folder...")
        self.folder_btn.clicked.connect(self.choose_folder)
        self.folder_label = QLabel()
        self._update_folder_label()

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Style:"))
        controls.addWidget(self.style_box)
        controls.addWidget(QLabel("Size:"))
        controls.addWidget(self.size_box)
        controls.addWidget(self.live_box)
        controls.addWidget(QLabel("Camera:"))
        controls.addWidget(self.cam_spin)
        controls.addStretch(1)
        controls.addWidget(self.capture_btn)
        controls.addWidget(self.save_btn)

        folder_row = QHBoxLayout()
        folder_row.addWidget(self.folder_btn)
        folder_row.addWidget(self.folder_label, 1)

        ba = QGridLayout()
        ba.addWidget(QLabel("Before"), 0, 0)
        self.after_title = QLabel("After")
        ba.addWidget(self.after_title, 0, 1)
        ba.addWidget(self.before, 1, 0)
        ba.addWidget(self.after, 1, 1)

        root = QVBoxLayout()
        root.addWidget(self.preview, 3)
        root.addLayout(controls)
        root.addLayout(ba, 2)
        root.addLayout(folder_row)
        w = QWidget()
        w.setLayout(root)
        self.setCentralWidget(w)

        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self.capture)
        QShortcut(QKeySequence.StandardKey.Save, self, activated=self.save)

    def _update_folder_label(self) -> None:
        self.folder_label.setText(f"Saving to: {self.cfg.resolved_output_dir()}")

    def _persist(self) -> None:
        if self.persist:
            try:
                settings_mod.save(self.cfg)
            except OSError:
                pass

    @property
    def style(self) -> str:
        return self.style_box.currentData()

    def _style_changed(self) -> None:
        self.cfg.style = self.style
        self._persist()
        if self.live_box.isChecked():
            self.statusBar().showMessage(f"Switching to {models.STYLES[self.style].label}...")

    def _size_changed(self) -> None:
        self.cfg.capture_max_side = int(self.size_box.currentData())
        self._persist()

    def _live_toggled(self, on: bool) -> None:
        self.cfg.live_stylize = on
        self._persist()

    def _camera_changed(self, idx: int) -> None:
        self.cfg.camera_index = idx
        self._persist()
        self.start_camera(idx)

    # -- camera ----------------------------------------------------------------
    def start_camera(self, index: int) -> None:
        self.stop_camera()
        source: FrameSource = self.source_factory(index)
        self.camera = CameraWorker(source)
        self.camera.frame_ready.connect(self.on_frame)
        self.camera.error.connect(self.on_camera_error)
        self.camera.waiting.connect(self.on_camera_waiting)
        self.camera.start()

    def stop_camera(self) -> None:
        if self.camera is not None:
            if not self.camera.stop():
                _keep_until_finished(self.camera)
            self.camera = None

    @Slot(object)
    def on_frame(self, _frame: np.ndarray) -> None:
        frame = self.camera.latest() if self.camera else None
        if frame is None:
            return
        if self.live_box.isChecked():
            if not self.infer.preview_busy:
                self.infer.submit_preview(frame, self.style, self.cfg.preview_max_side)
            if self._preview_style != self.style:
                # The first picture in a new style can take a few seconds. Show the
                # plain camera until then, not the old style.
                self.preview.set_image(frame)
        else:
            self.preview.set_image(frame)

    @Slot(object, str)
    def on_preview_done(self, out: np.ndarray, style: str) -> None:
        if style != self.style:
            return      # started before the style was switched
        if self.live_box.isChecked() and self.camera is not None:
            self._preview_style = style
            self.preview.set_image(out)
            s = self.infer.stylizer
            self.statusBar().showMessage(
                f"Live {style}: {s.last_seconds * 1000:.0f} ms ({s.last_provider})")

    @Slot(str)
    def on_camera_waiting(self, msg: str) -> None:
        if self.sender() in (None, self.camera):
            self.preview.setText(msg)
            self.statusBar().showMessage(msg)

    @Slot(str)
    def on_camera_error(self, msg: str) -> None:
        if self.sender() not in (None, self.camera):
            return      # a late message from a camera we already switched away from
        self.stop_camera()      # so Capture can't reuse the dead camera's last frame
        self.preview.set_image(None)
        self.preview.setText(msg)
        self.statusBar().showMessage(msg)

    # -- capture / save ----------------------------------------------------------
    def capture(self) -> int | None:
        frame = self.camera.latest() if self.camera else None
        if frame is None:
            self.statusBar().showMessage("No camera frame yet.")
            return None
        self.before.set_image(frame)
        self.after.set_image(None)
        label = models.STYLES[self.style].label
        self.after_title.setText("After")
        self.after.setText(f"Painting in the style of {label}...")
        self.capture_btn.setEnabled(False)
        self.pending_capture = self.infer.submit_capture(
            frame, self.style, int(self.size_box.currentData()))
        return self.pending_capture

    @Slot(int, object, object, str, float, str)
    def on_capture_done(self, job_id: int, orig: np.ndarray, out: np.ndarray,
                        style: str, secs: float, provider: str) -> None:
        self.capture_btn.setEnabled(True)
        self.last_original, self.last_stylized, self.last_style = orig, out, style
        self.before.set_image(orig)
        self.after.set_image(out)
        self.after_title.setText(f"After: {models.STYLES[style].label}")
        self.save_btn.setEnabled(True)
        self.statusBar().showMessage(
            f"{models.STYLES[style].label}: {secs:.2f} s on {provider or 'CPU'} "
            f"({out.shape[1]}x{out.shape[0]})")
        if self.pending_capture == job_id:
            self.pending_capture = None

    @Slot(int, str)
    def on_failed(self, job_id: int, msg: str) -> None:
        if job_id >= 0:
            self.capture_btn.setEnabled(True)
            self.after.setText("Failed")
            self.pending_capture = None
            QMessageBox.warning(self, "ArtCam", f"Stylizing failed:\n{msg}")
        self.statusBar().showMessage(f"Error: {msg}")

    def save(self) -> tuple[Path, Path] | None:
        if self.last_original is None or self.last_stylized is None:
            return None
        self.last_saved = storage.save_pair(
            self.last_original, self.last_stylized, self.last_style,
            self.cfg.resolved_output_dir())
        self.statusBar().showMessage(f"Saved {self.last_saved[1].name} and "
                                     f"{self.last_saved[0].name}")
        return self.last_saved

    def choose_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Save pictures to",
                                             str(self.cfg.resolved_output_dir()))
        if d:
            self.cfg.output_dir = d
            self._update_folder_label()
            self._persist()

    # -- shutdown ------------------------------------------------------------------
    def shutdown(self) -> None:
        if self._shut_down:
            return      # closing the window and quitting both end up here
        self._shut_down = True
        self.stop_camera()
        if not self.infer.stop():
            _keep_until_finished(self.infer)

    def closeEvent(self, e):
        self.shutdown()
        super().closeEvent(e)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="artcam", description="Webcam neural style booth")
    ap.add_argument("--camera", type=int, help="camera device index (default: last used)")
    ap.add_argument("--image", help="use this image as a fake camera (no webcam needed)")
    ap.add_argument("--provider", help="force cpu / coreml / directml / cuda")
    args = ap.parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv[:1])
    cfg = settings_mod.load()
    if args.camera is not None:
        cfg.camera_index = args.camera
    factory = None
    if args.image:
        factory = lambda _idx: FakeCamera(path=args.image)
    from .stylize import choose_providers
    stylizer = Stylizer(providers=choose_providers(forced=args.provider))
    win = MainWindow(source_factory=factory, stylizer=stylizer, cfg=cfg)
    win.show()
    app.aboutToQuit.connect(win.shutdown)           # however the app is quit
    signal.signal(signal.SIGINT, signal.SIG_DFL)    # Ctrl+C in the terminal just ends it
    code = app.exec()
    if _finishing:
        # A thread is stuck in a system call. Leaving normally would delete it
        # while it runs, which Qt reports as a crash.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
