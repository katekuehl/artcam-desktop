"""Tiny JSON settings file in the platform config dir."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from platformdirs import user_config_dir

from .models import DEFAULT_STYLE, STYLES
from .storage import default_output_dir


@dataclass
class Settings:
    output_dir: str = ""
    style: str = DEFAULT_STYLE
    camera_index: int = 0
    capture_max_side: int = 1024   # 0 = full camera resolution
    preview_max_side: int = 320
    live_stylize: bool = False

    def resolved_output_dir(self) -> Path:
        return Path(self.output_dir) if self.output_dir else default_output_dir()


def settings_path() -> Path:
    env = os.environ.get("ARTCAM_CONFIG_DIR")
    base = Path(env) if env else Path(user_config_dir("ArtCam", appauthor=False))
    return base / "settings.json"


def load(path: Path | None = None) -> Settings:
    p = path or settings_path()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Settings()
    known = {f.name for f in fields(Settings)}
    s = Settings()
    for k, v in raw.items():
        if k in known:
            try:
                setattr(s, k, type(getattr(s, k))(v))
            except (TypeError, ValueError):
                pass
    if s.style not in STYLES:   # e.g. a style removed since the file was saved
        s.style = DEFAULT_STYLE
    return s


def save(s: Settings, path: Path | None = None) -> Path:
    p = path or settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(s), indent=2), encoding="utf-8")
    return p
