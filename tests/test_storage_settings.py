from __future__ import annotations

from datetime import datetime

import cv2
import numpy as np

from artcam import settings, storage


def test_save_pair_writes_readable_pngs(tmp_path, image):
    styl = 255 - image
    o, s = storage.save_pair(image, styl, "great-wave", tmp_path,
                             now=datetime(2026, 12, 21, 9, 5, 7))
    assert o.name == "20261221-090507_orig.png"
    assert s.name == "20261221-090507_great-wave.png"
    assert np.array_equal(cv2.imread(str(o)), image)
    assert np.array_equal(cv2.imread(str(s)), styl)


def test_save_pair_avoids_collisions(tmp_path, image):
    now = datetime(2026, 12, 21, 9, 5, 7)
    a = storage.save_pair(image, image, "scream", tmp_path, now=now)
    b = storage.save_pair(image, image, "scream", tmp_path, now=now)
    c = storage.save_pair(image, image, "udnie", tmp_path, now=now)
    assert b[1].name == "20261221-090507-2_scream.png"
    assert c[0].name == "20261221-090507-3_orig.png"   # _orig taken by both earlier saves
    assert len({*a, *b, *c}) == 6


def test_save_pair_creates_dir_and_unicode_path(tmp_path, image):
    d = tmp_path / "Bilder ünd Fotos" / "ArtCam"
    o, s = storage.save_pair(image, image, "weird/name", d)
    assert o.exists() and s.exists()
    assert "/" not in s.name.replace(str(d), "")


def test_default_output_dir():
    d = storage.default_output_dir()
    assert d.name == "ArtCam"


def test_settings_round_trip(tmp_path):
    p = tmp_path / "cfg" / "settings.json"
    assert settings.load(p) == settings.Settings()
    s = settings.Settings(output_dir=str(tmp_path), style="udnie", camera_index=1,
                          capture_max_side=512, live_stylize=True)
    settings.save(s, p)
    assert settings.load(p) == s


def test_settings_tolerates_junk(tmp_path):
    p = tmp_path / "settings.json"
    p.write_text('{"style": "scream", "camera_index": "x", "unknown": 1}')
    s = settings.load(p)
    assert s.style == "scream" and s.camera_index == 0
    p.write_text('{"style": "rain-princess"}')   # removed style falls back to the default
    assert settings.load(p).style == settings.Settings().style
    p.write_text("not json")
    assert settings.load(p) == settings.Settings()
