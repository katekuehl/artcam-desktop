"""Style registry, bundled painting styles, and the model downloader.

Every style is based on an artwork that is out of copyright (checked
2026-12-22). There are two kinds:

  * Bundled: Google Magenta's arbitrary image stylization transfer network
    (Apache-2.0) plus a small set of numbers per painting, both in ``assets/``.
    Built by ``scripts/build_styles.py``; nothing is downloaded.
  * Downloaded: Udnie, a "fast neural style" ONNX model (opset 9) from the ONNX
    Model Zoo, trained with the PyTorch examples TransformerNet (BSD-3-Clause).

Udnie hosting (checked 2026-12-26):
  * Primary: Hugging Face repo ``onnxmodelzoo/udnie-9``. The file is at the top
    level, not in a ``model`` folder as in the GitHub zoo. The card metadata says Apache-2.0 while the README body says BSD-3-Clause.
  * Fallback: the GitHub LFS media URL from ``onnx/models``. The zoo README says
    GitHub LFS downloads were retired on 1 Jul 2025, but on 2026-12-26 the URL
    still served the file. That may stop at any time.

A download is only kept if it matches the recorded SHA-256; otherwise the next
URL is tried.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from platformdirs import user_cache_dir

HF_BASE = "https://huggingface.co/onnxmodelzoo/udnie-9/resolve/main"
GH_BASE = (
    "https://media.githubusercontent.com/media/onnx/models/main/"
    "validated/vision/style_transfer/fast_neural_style/model"
)

LICENSE_NOTE = (
    "Bundled styles: Apache-2.0 (Google Magenta arbitrary image stylization). "
    "Udnie weights: BSD-3-Clause (pytorch/examples fast_neural_style; ONNX Model Zoo README). "
    "All source artworks are out of copyright."
)

ASSETS = Path(__file__).resolve().parent / "assets"
TRANSFER_MODEL = ASSETS / "magenta-transfer.onnx"
STYLE_VALUES = ASSETS / "styles.npz"


@dataclass(frozen=True)
class StyleModel:
    key: str
    label: str
    filename: str
    sha256: str | None = None
    urls: tuple[str, ...] = field(default_factory=tuple)
    artwork: str = ""
    bundled: bool = False


# key, label, artwork. Add your own with scripts/build_styles.py.
PAINTINGS = [
    ("starry-night", "Starry Night", "The Starry Night, Vincent van Gogh, 1889"),
    ("great-wave", "Great Wave", "The Great Wave off Kanagawa, Katsushika Hokusai, c. 1831"),
    ("scream", "The Scream", "The Scream, Edvard Munch, 1893"),
    ("composition-vii", "Composition VII", "Composition VII, Wassily Kandinsky, 1913"),
    ("night-cafe", "Night Café", "The Night Café, Vincent van Gogh, 1888"),
    ("edtaonisl", "Edtaonisl", "Edtaonisl, Francis Picabia, 1913"),
]

STYLES: dict[str, StyleModel] = {
    key: StyleModel(key, label, TRANSFER_MODEL.name, artwork=artwork, bundled=True)
    for key, label, artwork in PAINTINGS
}
STYLES["udnie"] = StyleModel(
    key="udnie",
    label="Udnie",
    filename="udnie-9.onnx",
    sha256="8656b6ce7dec8f22ee13c2d557d6b67bd6f550dde88d0f2e7c9972aeb765cc0d",
    urls=(f"{HF_BASE}/udnie-9.onnx", f"{GH_BASE}/udnie-9.onnx"),
    artwork="Udnie, Francis Picabia, 1913",
)
DEFAULT_STYLE = "starry-night"


def bundled_model_bytes(key: str) -> bytes:
    """The transfer network with one painting's normalization values filled in."""
    import numpy as np
    import onnx
    from onnx import numpy_helper

    with np.load(STYLE_VALUES) as styles:
        values = styles[key]
    model = onnx.load(str(TRANSFER_MODEL))
    inits = {i.name: i for i in model.graph.initializer}
    pos = 0
    for node in model.graph.node:   # same layer order as build_styles.STYLED
        if node.op_type != "InstanceNormalization":
            continue
        for name in node.input[1:3]:   # scale, then bias
            n = inits[name].dims[0]
            inits[name].CopyFrom(numpy_helper.from_array(values[pos:pos + n], name))
            pos += n
    if pos != len(values):
        raise ValueError(f"{key}: style values don't fit the transfer model")
    return model.SerializeToString()


class DownloadError(RuntimeError):
    pass


Fetcher = Callable[[str, Path], None]


def models_dir() -> Path:
    """Where models live. Override with ARTCAM_MODELS_DIR."""
    env = os.environ.get("ARTCAM_MODELS_DIR")
    d = Path(env) if env else Path(user_cache_dir("ArtCam", appauthor=False)) / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def model_path(key: str, directory: Path | None = None) -> Path:
    if STYLES[key].bundled:
        return TRANSFER_MODEL
    return (directory or models_dir()) / STYLES[key].filename


def is_installed(key: str, directory: Path | None = None, verify: bool = False) -> bool:
    p = model_path(key, directory)
    if not p.is_file():
        return False
    if verify and STYLES[key].sha256:
        return sha256_file(p) == STYLES[key].sha256
    return True


def installed_styles(directory: Path | None = None) -> list[str]:
    return [k for k in STYLES if is_installed(k, directory)]


def urllib_fetch(url: str, dest: Path, timeout: float = 60.0) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "ArtCam/0.2"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def ensure_model(
    key: str,
    directory: Path | None = None,
    fetch: Fetcher = urllib_fetch,
    log: Callable[[str], None] = lambda s: None,
) -> Path:
    """Return the local path of a style model, downloading it if needed.

    Each URL is tried in turn. A download is only kept if its SHA-256 matches
    the registry value (when one is recorded). Writes are atomic: a temp file is
    renamed into place only after verification.
    """
    if key not in STYLES:
        raise KeyError(f"unknown style {key!r}; known: {', '.join(STYLES)}")
    spec = STYLES[key]
    if spec.bundled:
        return TRANSFER_MODEL
    directory = directory or models_dir()
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / spec.filename
    if dest.is_file():
        if spec.sha256 is None or sha256_file(dest) == spec.sha256:
            return dest
        log(f"{spec.filename}: checksum mismatch on disk, re-downloading")
        dest.unlink()

    errors: list[str] = []
    for url in spec.urls:
        fd, tmp_name = tempfile.mkstemp(prefix=spec.filename + ".", suffix=".part", dir=directory)
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            log(f"downloading {spec.filename} from {url}")
            fetch(url, tmp)
            if spec.sha256:
                got = sha256_file(tmp)
                if got != spec.sha256:
                    raise DownloadError(f"sha256 mismatch: expected {spec.sha256}, got {got}")
            os.replace(tmp, dest)
            return dest
        except Exception as e:  # noqa: BLE001 - try the next mirror
            errors.append(f"{url}: {e}")
            log(f"  failed: {e}")
        finally:
            if tmp.exists():
                tmp.unlink()
    raise DownloadError(f"could not download {spec.filename}:\n  " + "\n  ".join(errors))


def ensure_all(
    keys: Iterable[str] | None = None,
    directory: Path | None = None,
    fetch: Fetcher = urllib_fetch,
    log: Callable[[str], None] = print,
) -> dict[str, Path | Exception]:
    results: dict[str, Path | Exception] = {}
    for k in keys or STYLES:
        try:
            results[k] = ensure_model(k, directory, fetch, log)
        except Exception as e:  # noqa: BLE001
            results[k] = e
    return results
