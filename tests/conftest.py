from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def make_dummy_style_model(path: Path, size: int = 224) -> Path:
    """Tiny stand-in for a fast-neural-style model with the same interface:
    input1 float32 [1,3,224,224] -> output1, opset 9. The graph is a reflect Pad
    + a 3x3 Conv that inverts colours (255 - x) + a crop back to size, so it
    exercises padding, dynamic resizing and the output clipping path."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w = np.zeros((3, 3, 3, 3), np.float32)
    for c in range(3):
        w[c, c, 1, 1] = -1.0
    b = np.full((3,), 255.0, np.float32)
    nodes = [
        helper.make_node("Pad", ["input1"], ["p"], mode="reflect", pads=[0, 0, 1, 1, 0, 0, 1, 1]),
        helper.make_node("Conv", ["p", "W", "B"], ["output1"], kernel_shape=[3, 3]),
    ]
    graph = helper.make_graph(
        nodes, "dummy_style",
        [helper.make_tensor_value_info("input1", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output1", TensorProto.FLOAT, [1, 3, size, size])],
        [numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")],
    )
    # List the initializers as graph inputs too, like the real zoo export.
    graph.input.extend([helper.make_tensor_value_info("W", TensorProto.FLOAT, w.shape),
                        helper.make_tensor_value_info("B", TensorProto.FLOAT, b.shape)])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)])
    model.ir_version = 7
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


@pytest.fixture
def dummy_model(tmp_path) -> Path:
    return make_dummy_style_model(tmp_path / "dummy-9.onnx")


def real_models_dir() -> Path:
    from artcam import models
    d = os.environ.get("ARTCAM_TEST_MODELS_DIR")
    return Path(d) if d else models.models_dir()


@pytest.fixture
def image() -> np.ndarray:
    from artcam.camera import demo_frame
    return demo_frame(120, 160)


@pytest.fixture(scope="session")
def qapp():
    widgets = pytest.importorskip("PySide6.QtWidgets")
    return widgets.QApplication.instance() or widgets.QApplication([])


@pytest.fixture
def wait_until(qapp):
    """Run the Qt event loop until cond() is true; False if it never is."""
    def wait(cond, timeout: float = 30.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            qapp.processEvents()
            if cond():
                return True
            time.sleep(0.01)
        return False
    return wait
