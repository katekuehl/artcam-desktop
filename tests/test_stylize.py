from __future__ import annotations

import numpy as np
import pytest

from artcam import models, stylize
from artcam.stylize import Stylizer, fit_size, postprocess, preprocess

from .conftest import real_models_dir


# -- pre / post-processing ---------------------------------------------------

def test_preprocess_shape_dtype_range(image):
    x = preprocess(image)
    assert x.shape == (1, 3, 120, 160)
    assert x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 255.0
    # BGR -> RGB: channel 0 of the tensor is the red channel of the image
    assert np.allclose(x[0, 0], image[:, :, 2])
    assert np.allclose(x[0, 2], image[:, :, 0])


def test_preprocess_resizes():
    img = np.zeros((480, 640, 3), np.uint8)
    assert preprocess(img, (240, 320)).shape == (1, 3, 240, 320)


def test_preprocess_rejects_gray():
    with pytest.raises(ValueError):
        preprocess(np.zeros((10, 10), np.uint8))


def test_round_trip_is_lossless(image):
    assert np.array_equal(postprocess(preprocess(image)), image)


def test_postprocess_clips_and_handles_nan():
    y = np.full((1, 3, 4, 5), 300.0, np.float32)
    y[0, 0, 0, 0] = -50.0
    y[0, 1, 0, 0] = np.nan
    out = postprocess(y)
    assert out.shape == (4, 5, 3) and out.dtype == np.uint8
    assert out.max() == 255
    assert out[0, 0, 2] == 0      # R channel (tensor ch 0) is last in BGR
    assert out[0, 0, 1] == 0      # NaN -> 0


def test_postprocess_resize_to_original():
    y = np.zeros((1, 3, 60, 80), np.float32)
    assert postprocess(y, (120, 160)).shape == (120, 160, 3)


@pytest.mark.parametrize("h,w,max_side,expect", [
    (480, 640, 320, (240, 320)),
    (1080, 1920, 512, (288, 512)),
    (97, 131, None, (96, 132)),
    (2, 2, None, (4, 4)),
    (720, 1280, 0, (720, 1280)),
])
def test_fit_size(h, w, max_side, expect):
    got = fit_size(h, w, max_side)
    assert got == expect
    assert got[0] % 4 == 0 and got[1] % 4 == 0


# -- provider choice ------------------------------------------------------------

def test_choose_providers_prefers_coreml():
    av = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    assert stylize.choose_providers(av) == av


def test_choose_providers_cpu_only():
    assert stylize.choose_providers(["CPUExecutionProvider"]) == ["CPUExecutionProvider"]


def test_choose_providers_forced(monkeypatch):
    av = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    assert stylize.choose_providers(av, forced="cpu") == ["CPUExecutionProvider"]
    # unavailable forced provider falls back to CPU
    assert stylize.choose_providers(av, forced="cuda") == ["CPUExecutionProvider"]
    monkeypatch.setenv("ARTCAM_PROVIDER", "coreml")
    assert stylize.choose_providers(av) == av


# -- running a model ----------------------------------------------------------------

def test_reshape_model_bytes(dummy_model):
    import onnx
    data = stylize.reshape_model_bytes(dummy_model.read_bytes(), 64, 96)
    m = onnx.load_from_string(data)
    dims = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    assert dims == [1, 3, 64, 96]
    assert [i.name for i in m.graph.input] == ["input1"]


def test_stylize_dummy_model_keeps_size(dummy_model, image):
    s = Stylizer(providers=["CPUExecutionProvider"], model_paths={"dummy": dummy_model})
    out = s.run(image, "dummy", max_side=None)
    assert out.shape == image.shape and out.dtype == np.uint8
    # the dummy model inverts colours
    assert np.abs(out.astype(int) - (255 - image.astype(int))).max() <= 1
    assert s.last_provider == "CPUExecutionProvider"


def test_stylize_downscales_and_caches_sessions(dummy_model):
    img = np.random.default_rng(0).integers(0, 256, (481, 643, 3), dtype=np.uint8)
    s = Stylizer(providers=["CPUExecutionProvider"], model_paths={"dummy": dummy_model},
                 max_sessions=2)
    assert s.run(img, "dummy", max_side=128).shape == img.shape
    assert s.run(img, "dummy", max_side=128, keep_size=False).shape == (96, 128, 3)
    assert len(s._sessions) == 1
    s.run(img, "dummy", max_side=64)
    s.run(img, "dummy", max_side=32)
    assert len(s._sessions) == 2   # LRU eviction


def test_runtime_failure_falls_back_to_cpu(dummy_model, image, monkeypatch):
    """If the accelerator session breaks at run time, retry on CPU."""
    s = Stylizer(providers=["CPUExecutionProvider"], model_paths={"dummy": dummy_model})
    s.providers = ["FakeAccelProvider", "CPUExecutionProvider"]
    real_session = Stylizer._session
    calls = {"n": 0}

    class Broken:
        def get_inputs(self):
            return [type("I", (), {"name": "input1"})()]
        def run(self, *a, **k):
            raise RuntimeError("accelerator exploded")

    def fake_session(self, style, h, w):
        calls["n"] += 1
        if self.providers[0] == "FakeAccelProvider":
            return Broken()
        return real_session(self, style, h, w)

    monkeypatch.setattr(Stylizer, "_session", fake_session)
    out = s.run(image, "dummy", max_side=None)
    assert out.shape == image.shape
    assert s.providers == ["CPUExecutionProvider"]
    assert calls["n"] == 2


def test_missing_model_without_download(tmp_path):
    s = Stylizer(model_dir=tmp_path, providers=["CPUExecutionProvider"], auto_download=False)
    with pytest.raises(FileNotFoundError):
        s.run(np.zeros((8, 8, 3), np.uint8), "udnie")


@pytest.mark.real_model
@pytest.mark.parametrize("style", list(models.STYLES))
def test_real_model(style):
    d = real_models_dir()
    if not models.is_installed(style, d):
        pytest.skip("real model not downloaded (run scripts/fetch_models.py)")
    assert models.is_installed(style, d, verify=True), "checksum mismatch"
    s = Stylizer(model_dir=d, providers=["CPUExecutionProvider"], auto_download=False)
    img = np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    out = s.run(img, style, max_side=None)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert out.std() > 1.0                       # not a blank image
    assert not np.array_equal(out, img)          # actually changed
    # non-square, non-224 input works after the shape rewrite
    assert s.run(np.zeros((120, 200, 3), np.uint8), style, 200).shape == (120, 200, 3)
