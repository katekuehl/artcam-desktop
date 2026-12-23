"""scripts/build_styles.py, run on a miniature copy of the Magenta model layout."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import pytest

from artcam import models
from artcam.stylize import Stylizer

spec = importlib.util.spec_from_file_location(
    "build_styles", Path(__file__).resolve().parents[1] / "scripts" / "build_styles.py")
build_styles = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_styles)

CH = 4   # channels everywhere, to keep the network tiny


class TfjsWriter:
    """Writes a TensorFlow.js frozen model: model.json plus two weight shards."""

    def __init__(self, seed):
        self.rng, self.nodes, self.weights = np.random.default_rng(seed), [], []

    def op(self, name, kind, *inputs, padding=None, strides=None, ksize=None, epsilon=None):
        attr = {}
        if padding:
            attr["padding"] = {"s": list(padding.encode())}
        for key, v in (("strides", strides), ("ksize", ksize)):
            if v:
                attr[key] = {"list": {"i": ["1", str(v), str(v), "1"]}}
        if epsilon:
            attr["epsilon"] = {"f": epsilon}
        self.nodes.append({"name": name, "op": kind, "input": list(inputs), "attr": attr})
        return name

    def weight(self, name, value):
        self.weights.append((name, np.asarray(value)))
        return name

    def random(self, name, *shape, scale=0.3):
        return self.weight(name, (self.rng.standard_normal(shape) * scale).astype(np.float32))

    def batchnorm(self, name, x):
        ones, zeros = np.ones(CH, np.float32), np.zeros(CH, np.float32)
        return self.op(name, "FusedBatchNorm", x, self.weight(name + "/g", ones), self.random(name + "/b", CH),
                       self.weight(name + "/m", zeros), self.weight(name + "/v", ones), epsilon=1e-3)

    def save(self, folder):
        folder.mkdir(parents=True)
        raw = b"".join(v.tobytes() for _, v in self.weights)
        (folder / "shard1").write_bytes(raw[:101])       # split mid-number on purpose
        (folder / "shard2").write_bytes(raw[101:])
        (folder / "model.json").write_text(json.dumps({
            "modelTopology": {"node": self.nodes},
            "weightsManifest": [{"paths": ["shard1", "shard2"], "weights": [
                {"name": n, "shape": list(v.shape), "dtype": v.dtype.name} for n, v in self.weights]}]}))


def write_style_net(folder):
    g = TfjsWriter(1)
    x = g.op("c1", "Conv2D", "Placeholder", g.random("c1/w", 3, 3, 3, CH), padding="VALID", strides=2)
    x = g.op("r1", "Relu6", g.batchnorm("bn1", x))
    a = g.op("max", "MaxPool", x, padding="SAME", strides=1, ksize=3)
    b = g.op("avg", "AvgPool", x, padding="SAME", strides=1, ksize=3)
    x = g.op("cat", "ConcatV2", a, b, g.weight("axis", np.array(3, np.int32)))
    x = g.op("mean", "Mean", x, "axes")
    x = g.op("Conv/Conv2D", "Conv2D", x, g.random("Conv/w", 1, 1, 2 * CH, 100), padding="SAME", strides=1)
    g.op("Conv/BiasAdd", "BiasAdd", x, g.random("Conv/b", 100))
    g.save(folder)


def write_transfer_net(folder):
    g = TfjsWriter(2)
    pads = g.weight("pads", np.array([[0, 0], [1, 1], [1, 1], [0, 0]], np.int32))
    eps = g.weight("eps", np.float32(1e-3))

    def conv(layer, cin, cout, strides=1):
        name = f"transformer/{layer}/Conv2D"
        g.op(name, "Conv2D", g.op(f"{layer}/Pad", "Pad", "x", pads),
             g.random(name + "/w", 3, 3, cin, cout), padding="VALID", strides=strides)

    for i in (1, 2, 3):
        layer = f"contract/conv{i}"
        conv(layer, 3 if i == 1 else CH, CH, 1 if i == 1 else 2)
        g.batchnorm(f"transformer/{layer}/BatchNorm/FusedBatchNorm", "x")
    for layer in build_styles.STYLED:
        out = 3 if layer == "expand/conv3/conv" else CH
        conv(layer, CH, out)
        bn = f"transformer/{layer}/StyleNorm/batchnorm/"
        source = {}
        for part in ("scale", "bias"):
            p = f"style_params/{layer}/{part}"
            c = g.op(p + "/conv", "Conv2D", "Placeholder_1", g.random(p + "/w", 1, 1, 100, out), padding="SAME")
            b = g.op(p + "/add", "BiasAdd", c, g.random(p + "/b", out))
            source[part] = g.op(p + "/dims", "ExpandDims", g.op(p + "/squeeze", "Squeeze", b), "dim")
        g.op(bn + "add", "Add", "variance", eps)
        g.op(bn + "mul", "Mul", "rsqrt", source["scale"])
        g.op(bn + "sub", "Sub", source["bias"], "mean")
    g.save(folder)


@pytest.fixture
def magenta(tmp_path):
    root = tmp_path / "magenta"
    write_style_net(root / "saved_model_style_inception_js")
    write_transfer_net(root / "saved_model_transformer_js")
    return root


def paint(path, seed):
    img = np.random.default_rng(seed).integers(0, 256, (70, 90, 3), np.uint8)
    path.write_bytes(cv2.imencode(path.suffix, img)[1].tobytes())


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["build_styles.py", *map(str, args)])
    return build_styles.main()


def test_builds_working_styles_and_keeps_existing_ones(magenta, tmp_path, monkeypatch, image):
    paintings, out = tmp_path / "paintings", tmp_path / "assets"
    paintings.mkdir()
    paint(paintings / "scream.png", 1)
    paint(paintings / "night-cafe.jpg", 2)
    (paintings / "notes.txt").write_text("ignored")
    assert run(monkeypatch, magenta, paintings, "--out", out) == 0
    with np.load(out / "styles.npz") as f:
        first = dict(f)
    assert set(first) == {"scream", "night-cafe"}

    # A second run adds a style and leaves the others alone.
    more = tmp_path / "more"
    more.mkdir()
    paint(more / "great-wave.png", 3)
    assert run(monkeypatch, magenta, more, "--out", out) == 0
    with np.load(out / "styles.npz") as f:
        assert set(f.files) == {"scream", "night-cafe", "great-wave"}
        assert np.array_equal(f["scream"], first["scream"])

    # The app can run what the script wrote.
    monkeypatch.setattr(models, "TRANSFER_MODEL", out / "magenta-transfer.onnx")
    monkeypatch.setattr(models, "STYLE_VALUES", out / "styles.npz")
    s = Stylizer(providers=["CPUExecutionProvider"], auto_download=False)
    results = [s.run(image, k, None) for k in ("scream", "night-cafe", "great-wave")]
    assert all(r.shape == image.shape and r.std() > 1 for r in results)
    assert not np.array_equal(results[0], results[1])


def test_load_tfjs_reads_across_shards(magenta):
    nodes, w = build_styles.load_tfjs(magenta / "saved_model_transformer_js")
    assert w["pads"].tolist() == [[0, 0], [1, 1], [1, 1], [0, 0]]
    assert w["eps"] == np.float32(1e-3)
    assert nodes["transformer/contract/conv1/Conv2D"]["op"] == "Conv2D"


def test_unsupported_layer_is_refused(tmp_path):
    g = TfjsWriter(0)
    g.op("Conv/BiasAdd", "Softmax", "Placeholder")
    g.save(tmp_path / "net")
    with pytest.raises(ValueError, match="unsupported op Softmax"):
        build_styles.convert_style_net(tmp_path / "net")


def test_load_painting_crops_the_centre(tmp_path):
    img = np.zeros((60, 100, 3), np.uint8)
    img[:, 20:80] = (255, 0, 0)          # blue centre square, black sides
    p = tmp_path / "p.png"
    cv2.imwrite(str(p), img)
    x = build_styles.load_painting(p)
    assert x.shape == (1, 3, 256, 256) and x.dtype == np.float32
    assert x[0, 2].min() == 1.0 and x[0, :2].max() == 0.0     # RGB, 0-1
    with pytest.raises(SystemExit):
        build_styles.load_painting(tmp_path / "missing.png")


def test_shipped_model_uses_the_same_layer_order():
    m = onnx.load(str(models.TRANSFER_MODEL))
    norms = [n for n in m.graph.node if n.op_type == "InstanceNormalization"]
    assert [n.input[1] for n in norms] == [layer + "/scale" for layer in build_styles.STYLED]
    assert [n.input[2] for n in norms] == [layer + "/bias" for layer in build_styles.STYLED]
