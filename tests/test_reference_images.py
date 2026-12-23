"""Compare each style's output with a stored picture.

The references for the bundled styles were made by running the original
TensorFlow.js Magenta model on photo.png, so they check ArtCam's converted model
against an independent implementation. udnie.png was made with ArtCam itself and
only guards against changes.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from artcam import models
from artcam.stylize import Stylizer

from .conftest import real_models_dir

REFERENCE = Path(__file__).parent / "reference"
# Average difference per pixel, 0-255. Matching runs differ by about 0.001 and
# the two most similar styles by 30, so this allows for platform rounding only.
TOLERANCE = 2.0


def read(name: str) -> np.ndarray:
    return cv2.imread(str(REFERENCE / f"{name}.png"))


def difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(int) - b.astype(int)).mean())


@pytest.mark.parametrize("style", list(models.STYLES))
def test_style_matches_reference(style):
    if not models.is_installed(style, real_models_dir()):
        pytest.skip("not downloaded (run scripts/fetch_models.py)")
    s = Stylizer(model_dir=real_models_dir(), providers=["CPUExecutionProvider"], auto_download=False)
    assert difference(s.run(read("photo"), style, max_side=None), read(style)) < TOLERANCE


def test_references_are_distinct_enough_to_catch_a_mixup():
    images = [read(k) for k in ["photo", *models.STYLES]]
    for i, a in enumerate(images):
        for b in images[:i]:
            assert difference(a, b) > 10 * TOLERANCE
