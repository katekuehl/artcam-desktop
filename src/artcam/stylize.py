"""ONNX Runtime wrapper for the style models. No Qt in here.

Model facts (the bundled Magenta model is built with the same interface as the
fast-neural-style zoo files, checked 2026-12-21):
  * input  ``input1``  float32 [1, 3, 224, 224], RGB, values 0-255
  * output ``output1`` float32 [1, 3, 224, 224], roughly 0-255 (needs clipping)
  * The graph is fully convolutional, but the exported shape is fixed at 224x224
    and the initializers are listed as graph inputs (blocks constant folding).

So before building a session we rewrite the graph in memory: drop initializers
from the input list and set the H/W dims to the size we will actually run. A
fixed shape per session is what the CoreML execution provider prefers; sessions
are cached per (style, height, width). Height and width are rounded to
multiples of 4 because the network downsamples twice by 2.
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from . import models

PROVIDER_PREFERENCE = (
    "CoreMLExecutionProvider",   # macOS (GPU / Neural Engine)
    "DmlExecutionProvider",      # Windows, onnxruntime-directml
    "CUDAExecutionProvider",     # Linux/Windows, onnxruntime-gpu
    "CPUExecutionProvider",
)

_PROVIDER_ALIASES = {
    "cpu": "CPUExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "directml": "DmlExecutionProvider",
    "dml": "DmlExecutionProvider",
    "cuda": "CUDAExecutionProvider",
}


# --------------------------------------------------------------------------- #
# Pre / post-processing
# --------------------------------------------------------------------------- #

def fit_size(h: int, w: int, max_side: int | None, multiple: int = 4) -> tuple[int, int]:
    """Scale (h, w) so the longer side is <= max_side, then round each side to
    the nearest multiple of ``multiple`` (never below ``multiple``)."""
    if max_side and max(h, w) > max_side:
        s = max_side / max(h, w)
        h, w = h * s, w * s
    def r(v: float) -> int:
        return max(multiple, int(round(v / multiple)) * multiple)
    return r(h), r(w)


def preprocess(bgr: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    """uint8 BGR HxWx3 -> float32 RGB NCHW 1x3xhxw with values 0-255."""
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got shape {bgr.shape}")
    img = bgr
    if size is not None and (img.shape[0], img.shape[1]) != size:
        interp = cv2.INTER_AREA if size[0] < img.shape[0] else cv2.INTER_LINEAR
        img = cv2.resize(img, (size[1], size[0]), interpolation=interp)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None].astype(np.float32))


def postprocess(out: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    """float32 NCHW (any range) -> uint8 BGR HxWx3, optionally resized to size=(h, w)."""
    if out.ndim == 4:
        out = out[0]
    if out.ndim != 3 or out.shape[0] != 3:
        raise ValueError(f"expected 3xHxW output, got shape {out.shape}")
    img = np.nan_to_num(out, nan=0.0, posinf=255.0, neginf=0.0)
    img = np.clip(img, 0.0, 255.0).transpose(1, 2, 0).astype(np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if size is not None and (bgr.shape[0], bgr.shape[1]) != size:
        bgr = cv2.resize(bgr, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    return bgr


# --------------------------------------------------------------------------- #
# Graph rewrite
# --------------------------------------------------------------------------- #

def reshape_model_bytes(model_bytes: bytes, height: int, width: int) -> bytes:
    """Return a serialized copy of the model with input/output H/W fixed to
    (height, width), initializers removed from graph inputs, and stale
    value_info shape annotations cleared."""
    import onnx  # imported lazily: only needed when building a session

    m = onnx.load_from_string(model_bytes)
    g = m.graph
    inits = {i.name for i in g.initializer}
    real_inputs = [i for i in g.input if i.name not in inits]
    del g.input[:]
    g.input.extend(real_inputs)
    for t in list(g.input) + list(g.output):
        dims = t.type.tensor_type.shape.dim
        if len(dims) == 4:
            dims[2].dim_value = height
            dims[3].dim_value = width
    del g.value_info[:]
    return m.SerializeToString()


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #

def choose_providers(
    available: Sequence[str] | None = None,
    forced: str | None = None,
) -> list[str]:
    """Ordered provider list: best accelerator first, CPU always last.

    ``forced`` (or the ARTCAM_PROVIDER env var) may be cpu/coreml/directml/cuda
    or a full provider name. An unavailable forced provider falls back to CPU.
    """
    if available is None:
        import onnxruntime as ort
        available = ort.get_available_providers()
    forced = forced or os.environ.get("ARTCAM_PROVIDER")
    if forced:
        name = _PROVIDER_ALIASES.get(forced.lower(), forced)
        chosen = [name] if name in available and name != "CPUExecutionProvider" else []
        return chosen + ["CPUExecutionProvider"]
    out = [p for p in PROVIDER_PREFERENCE if p in available and p != "CPUExecutionProvider"]
    return out + ["CPUExecutionProvider"]


def _provider_options(name: str) -> dict:
    if name == "CoreMLExecutionProvider":
        cache = models.models_dir().parent / "coreml-cache"
        cache.mkdir(parents=True, exist_ok=True)
        return {
            "ModelFormat": "MLProgram",   # InstanceNorm is only supported in MLProgram
            "MLComputeUnits": "ALL",
            "ModelCacheDirectory": str(cache),
        }
    return {}


# --------------------------------------------------------------------------- #
# Stylizer
# --------------------------------------------------------------------------- #

class Stylizer:
    """Thread-safe, lazily loading style transfer runner.

    >>> s = Stylizer()
    >>> out = s.run(frame_bgr, "starry-night", max_side=512)   # same HxW as frame_bgr
    """

    def __init__(
        self,
        model_dir: Path | None = None,
        providers: Sequence[str] | None = None,
        max_sessions: int = 6,
        auto_download: bool = True,
        log: Callable[[str], None] = lambda s: None,
        model_paths: dict[str, Path] | None = None,
    ):
        self.model_dir = model_dir
        self.providers = list(providers) if providers else choose_providers()
        self.max_sessions = max_sessions
        self.auto_download = auto_download
        self.log = log
        self._paths = dict(model_paths or {})
        self._bytes: dict[str, bytes] = {}
        self._sessions: OrderedDict[tuple[str, int, int], object] = OrderedDict()
        self._active_provider: dict[tuple[str, int, int], str] = {}
        self._lock = threading.RLock()
        self.last_seconds: float = 0.0
        self.last_provider: str = ""

    # -- model loading -------------------------------------------------------
    def model_file(self, style: str) -> Path:
        if style in self._paths:
            return self._paths[style]
        if self.auto_download:
            p = models.ensure_model(style, self.model_dir, log=self.log)
        else:
            p = models.model_path(style, self.model_dir)
            if not p.is_file():
                raise FileNotFoundError(f"model for {style!r} not found at {p}")
        self._paths[style] = p
        return p

    def _session(self, style: str, h: int, w: int):
        import onnxruntime as ort

        key = (style, h, w)
        with self._lock:
            if key in self._sessions:
                self._sessions.move_to_end(key)
                return self._sessions[key]
            if style not in self._bytes:
                spec = models.STYLES.get(style)
                if spec and spec.bundled and style not in self._paths:
                    self._bytes[style] = models.bundled_model_bytes(style)
                else:
                    self._bytes[style] = self.model_file(style).read_bytes()
            data = reshape_model_bytes(self._bytes[style], h, w)
            so = ort.SessionOptions()
            so.log_severity_level = 3
            sess = None
            last_err: Exception | None = None
            # Try the accelerator first; on any failure fall back to CPU.
            for i in range(len(self.providers)):
                provs = self.providers[i:]
                try:
                    sess = ort.InferenceSession(
                        data, sess_options=so,
                        providers=[(p, _provider_options(p)) for p in provs],
                    )
                    break
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    self.log(f"provider {provs[0]} failed ({e}); trying next")
            if sess is None:
                raise RuntimeError(f"could not create session: {last_err}")
            self._sessions[key] = sess
            self._active_provider[key] = sess.get_providers()[0]
            while len(self._sessions) > self.max_sessions:
                old, _ = self._sessions.popitem(last=False)
                self._active_provider.pop(old, None)
            return sess

    # -- inference -----------------------------------------------------------
    def run(self, bgr: np.ndarray, style: str, max_side: int | None = 512,
            keep_size: bool = True) -> np.ndarray:
        """Stylize a uint8 BGR image. Returns uint8 BGR, same HxW as the input
        when keep_size is True (otherwise the processing size)."""
        h0, w0 = bgr.shape[:2]
        h, w = fit_size(h0, w0, max_side)
        sess = self._session(style, h, w)
        x = preprocess(bgr, (h, w))
        t = time.perf_counter()
        with self._lock:  # ORT sessions are thread-safe, but keep timing honest
            try:
                y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
            except Exception as e:  # noqa: BLE001
                # An accelerator (e.g. CoreML) can fail at first run even when
                # the session was created. Fall back to CPU for good.
                if self.providers == ["CPUExecutionProvider"]:
                    raise
                self.log(f"{self.providers[0]} failed at run time ({e}); using CPU")
                self.providers = ["CPUExecutionProvider"]
                self.clear()
                sess = self._session(style, h, w)
                t = time.perf_counter()
                y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        self.last_seconds = time.perf_counter() - t
        self.last_provider = self._active_provider.get((style, h, w), "")
        return postprocess(y, (h0, w0) if keep_size else None)

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()
            self._active_provider.clear()
