"""Save before/after pairs as PNG files."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re

import cv2
import numpy as np
from platformdirs import user_pictures_dir


def default_output_dir() -> Path:
    """~/Pictures/ArtCam (the platform's Pictures folder)."""
    try:
        pics = Path(user_pictures_dir())
    except Exception:  # noqa: BLE001
        pics = Path.home() / "Pictures"
    return pics / "ArtCam"


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", s).strip("-") or "style"


def _write_png(path: Path, bgr: np.ndarray) -> None:
    # imencode + write_bytes handles non-ASCII paths on Windows (cv2.imwrite does not).
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise IOError(f"PNG encode failed for {path}")
    path.write_bytes(buf.tobytes())


def pair_paths(out_dir: Path, style: str, now: datetime) -> tuple[Path, Path]:
    """Return non-colliding (original, stylized) paths:
    YYYYMMDD-HHMMSS_orig.png and YYYYMMDD-HHMMSS_<style>.png, with -2, -3, ...
    added to the stamp if either name already exists."""
    stamp = now.strftime("%Y%m%d-%H%M%S")
    style = _slug(style)
    n = 1
    while True:
        tag = stamp if n == 1 else f"{stamp}-{n}"
        orig = out_dir / f"{tag}_orig.png"
        styl = out_dir / f"{tag}_{style}.png"
        if not orig.exists() and not styl.exists():
            return orig, styl
        n += 1


def save_pair(
    original: np.ndarray,
    stylized: np.ndarray,
    style: str,
    out_dir: Path | str | None = None,
    now: datetime | None = None,
) -> tuple[Path, Path]:
    """Write both images; returns (original_path, stylized_path)."""
    out = Path(out_dir) if out_dir else default_output_dir()
    out.mkdir(parents=True, exist_ok=True)
    orig_p, styl_p = pair_paths(out, style, now or datetime.now())
    _write_png(orig_p, original)
    _write_png(styl_p, stylized)
    return orig_p, styl_p
