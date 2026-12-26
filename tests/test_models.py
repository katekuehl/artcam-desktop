from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from artcam import models

PAYLOAD = b"fake onnx bytes" * 100
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


@pytest.fixture
def fake_style(monkeypatch):
    spec = replace(models.STYLES["udnie"], sha256=PAYLOAD_SHA,
                   urls=("https://primary.example/m.onnx", "https://mirror.example/m.onnx"))
    monkeypatch.setitem(models.STYLES, "udnie", spec)
    return spec


class FakeFetcher:
    def __init__(self, responses: dict[str, bytes | Exception]):
        self.responses = responses
        self.calls: list[str] = []

    def __call__(self, url: str, dest: Path) -> None:
        self.calls.append(url)
        r = self.responses[url]
        if isinstance(r, Exception):
            raise r
        dest.write_bytes(r)


def test_registry():
    assert list(models.STYLES) == [
        "starry-night", "great-wave", "scream", "composition-vii", "night-cafe", "edtaonisl", "udnie"]
    assert models.DEFAULT_STYLE in models.STYLES
    for s in models.STYLES.values():
        assert re.search(r", (c\. )?1[89]\d\d$", s.artwork)   # artist and date are recorded
        assert s.bundled != bool(s.urls)
        assert s.bundled or len(s.sha256) == 64


def test_udnie_is_at_the_top_of_its_hugging_face_repo():
    assert models.STYLES["udnie"].urls[0] == (
        "https://huggingface.co/onnxmodelzoo/udnie-9/resolve/main/udnie-9.onnx")


def test_bundled_styles_match_assets(tmp_path):
    bundled = {k for k, s in models.STYLES.items() if s.bundled}
    with np.load(models.STYLE_VALUES) as f:
        assert set(f.files) == bundled
    # Each painting gives a different model, and none needs a download.
    assert len({models.bundled_model_bytes(k) for k in bundled}) == len(bundled)
    for k in bundled:
        assert models.is_installed(k, tmp_path)
        assert models.ensure_model(k, tmp_path, fetch=FakeFetcher({})) == models.TRANSFER_MODEL


def test_download_ok(tmp_path, fake_style):
    f = FakeFetcher({fake_style.urls[0]: PAYLOAD})
    p = models.ensure_model("udnie", tmp_path, fetch=f)
    assert p.read_bytes() == PAYLOAD
    assert f.calls == [fake_style.urls[0]]
    assert list(tmp_path.glob("*.part")) == []


def test_cached_file_not_redownloaded(tmp_path, fake_style):
    (tmp_path / fake_style.filename).write_bytes(PAYLOAD)
    f = FakeFetcher({})
    models.ensure_model("udnie", tmp_path, fetch=f)
    assert f.calls == []


def test_corrupt_cached_file_redownloaded(tmp_path, fake_style):
    (tmp_path / fake_style.filename).write_bytes(b"truncated")
    f = FakeFetcher({fake_style.urls[0]: PAYLOAD})
    assert models.ensure_model("udnie", tmp_path, fetch=f).read_bytes() == PAYLOAD


def test_bad_checksum_falls_back_to_mirror(tmp_path, fake_style):
    f = FakeFetcher({fake_style.urls[0]: b"wrong", fake_style.urls[1]: PAYLOAD})
    p = models.ensure_model("udnie", tmp_path, fetch=f)
    assert p.read_bytes() == PAYLOAD
    assert f.calls == list(fake_style.urls)


def test_network_error_falls_back_to_mirror(tmp_path, fake_style):
    f = FakeFetcher({fake_style.urls[0]: OSError("403"), fake_style.urls[1]: PAYLOAD})
    assert models.ensure_model("udnie", tmp_path, fetch=f).read_bytes() == PAYLOAD


def test_all_mirrors_fail(tmp_path, fake_style):
    f = FakeFetcher({fake_style.urls[0]: OSError("403"), fake_style.urls[1]: b"bad"})
    with pytest.raises(models.DownloadError) as e:
        models.ensure_model("udnie", tmp_path, fetch=f)
    assert "sha256 mismatch" in str(e.value)
    assert not (tmp_path / fake_style.filename).exists()
    assert list(tmp_path.glob("*.part")) == []


def test_unknown_style(tmp_path):
    with pytest.raises(KeyError):
        models.ensure_model("vangogh", tmp_path, fetch=FakeFetcher({}))


def test_ensure_all_reports_per_style(tmp_path, fake_style):
    f = FakeFetcher({fake_style.urls[0]: PAYLOAD})
    res = models.ensure_all(["udnie", "bogus"], tmp_path, fetch=f, log=lambda s: None)
    assert isinstance(res["udnie"], Path)
    assert isinstance(res["bogus"], KeyError)


def test_models_dir_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTCAM_MODELS_DIR", str(tmp_path / "m"))
    assert models.models_dir() == tmp_path / "m"
    assert (tmp_path / "m").is_dir()


def test_installed_styles(tmp_path, fake_style):
    bundled = [k for k, s in models.STYLES.items() if s.bundled]
    assert models.installed_styles(tmp_path) == bundled
    (tmp_path / fake_style.filename).write_bytes(PAYLOAD)
    assert models.installed_styles(tmp_path) == bundled + ["udnie"]
    assert models.is_installed("udnie", tmp_path, verify=True)


def test_fetch_models_script(tmp_path, fake_style, monkeypatch, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "fetch_models", Path(__file__).resolve().parents[1] / "scripts" / "fetch_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fake = FakeFetcher({fake_style.urls[0]: PAYLOAD})
    orig = models.ensure_all
    monkeypatch.setattr(models, "ensure_all", lambda keys, d: orig(keys, d, fetch=fake))
    assert mod.main(["udnie", "--dir", str(tmp_path)]) == 0
    assert (tmp_path / fake_style.filename).read_bytes() == PAYLOAD
    assert mod.main(["--list", "--dir", str(tmp_path)]) == 0
    assert "installed" in capsys.readouterr().out
