#!/usr/bin/env python3
"""Rebuild the bundled painting styles, or add your own painting.

The styles run on Google Magenta's arbitrary image stylization model
(Apache-2.0). A style network turns a painting into 100 numbers, and a transfer
network repaints a photo using them. ArtCam ships the transfer network plus
each painting's normalization values, not the paintings themselves.

    git clone https://github.com/reiinakano/arbitrary-image-stylization-tfjs /tmp/magenta
    uv run python scripts/build_styles.py /tmp/magenta PAINTINGS_DIR

PAINTINGS_DIR holds one <style-key>.jpg or .png per style. The results are
written to src/artcam/assets/. Styles already in styles.npz are kept unless a
painting with the same name replaces them. Then list any new key in PAINTINGS
in src/artcam/models.py. Only use paintings that are out of copyright.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ASSETS = Path(__file__).resolve().parents[1] / "src" / "artcam" / "assets"
RESIDUALS = [f"residual/residual{i}/conv{j}" for i in range(1, 6) for j in (1, 2)]
STYLED = RESIDUALS + ["expand/conv1/conv", "expand/conv2/conv", "expand/conv3/conv"]


def load_tfjs(folder: Path) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """Read a TensorFlow.js frozen model: (nodes by name, weights by name)."""
    manifest = json.loads((folder / "model.json").read_text())
    weights = {}
    for group in manifest["weightsManifest"]:
        raw = b"".join((folder / p).read_bytes() for p in group["paths"])
        pos = 0
        for w in group["weights"]:
            dtype = np.dtype(w["dtype"])
            n = int(np.prod(w["shape"]))
            weights[w["name"]] = np.frombuffer(raw, dtype, n, pos).reshape(w["shape"])
            pos += n * dtype.itemsize
    return {n["name"]: n for n in manifest["modelTopology"]["node"]}, weights


def _ints(node: dict, attr: str) -> list[int]:
    return [int(v) for v in node["attr"][attr]["list"]["i"]][1:3]


def _padding(node: dict) -> str:
    return "SAME_UPPER" if bytes(node["attr"]["padding"]["s"]) == b"SAME" else "VALID"


class Graph:
    def __init__(self):
        self.nodes, self.inits = [], []

    def const(self, name: str, value: np.ndarray) -> str:
        self.inits.append(numpy_helper.from_array(np.ascontiguousarray(value), name))
        return name

    def op(self, kind: str, inputs: list[str], out: str, **attrs) -> str:
        self.nodes.append(helper.make_node(kind, inputs, [out], **attrs))
        return out

    def model(self, name: str, in_shape, out_shape, inp="input1", out="output1") -> onnx.ModelProto:
        graph = helper.make_graph(
            self.nodes, name,
            [helper.make_tensor_value_info(inp, TensorProto.FLOAT, in_shape)],
            [helper.make_tensor_value_info(out, TensorProto.FLOAT, out_shape)], self.inits)
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)],
                              producer_name="artcam build_styles")
        m.ir_version = 7
        onnx.checker.check_model(m)
        return m


def batchnorm_inputs(g: Graph, name: str, node: dict, w: dict) -> list[str]:
    return [g.const(f"{name}/{k}", w[i]) for k, i in zip(("scale", "b", "mean", "var"), node["input"][1:])]


def convert_style_net(folder: Path) -> onnx.ModelProto:
    """Painting (1x3xHxW, 0-1) -> 1x100x1x1 style vector."""
    nodes, w = load_tfjs(folder)
    g = Graph()
    done: dict[str, str] = {"Placeholder": "input1"}

    def visit(name: str) -> str:
        if name in done:
            return done[name]
        n, kind = nodes[name], nodes[name]["op"]
        x = visit(n["input"][0])
        if kind == "Conv2D":
            k = g.const(name + "/w", w[n["input"][1]].transpose(3, 2, 0, 1))
            g.op("Conv", [x, k], name, strides=_ints(n, "strides"), auto_pad=_padding(n))
        elif kind == "FusedBatchNorm":
            g.op("BatchNormalization", [x, *batchnorm_inputs(g, name, n, w)], name,
                 epsilon=n["attr"]["epsilon"]["f"])
        elif kind == "Relu6":
            g.op("Clip", [x, g.const(name + "/lo", np.float32(0)), g.const(name + "/hi", np.float32(6))], name)
        elif kind == "ConcatV2":
            g.op("Concat", [x] + [visit(i) for i in n["input"][1:-1]], name, axis=1)
        elif kind in ("MaxPool", "AvgPool"):
            g.op("MaxPool" if kind == "MaxPool" else "AveragePool", [x], name,
                 kernel_shape=_ints(n, "ksize"), strides=_ints(n, "strides"), auto_pad=_padding(n))
        elif kind == "Mean":
            g.op("GlobalAveragePool", [x], name)
        elif kind == "BiasAdd":
            g.op("Add", [x, g.const(name + "/b", w[n["input"][1]].reshape(1, -1, 1, 1))], name)
        else:
            raise ValueError(f"unsupported op {kind} ({name})")
        done[name] = name
        return name

    out = visit("Conv/BiasAdd")
    return g.model("style_net", [1, 3, None, None], [1, 100, 1, 1], out=out)


def convert_transfer_net(folder: Path) -> tuple[onnx.ModelProto, dict[str, tuple]]:
    """Photo (1x3xHxW, 0-255) -> painted photo, same range, as the zoo models do.

    Style enters only through the scale and bias of 13 instance norms. They are
    left as placeholder initializers "<layer>/scale" and "<layer>/bias". The
    returned dict maps each one to the (weights, bias) that compute it from a
    style vector.
    """
    nodes, w = load_tfjs(folder)
    g = Graph()
    style_params: dict[str, tuple] = {}

    def conv(x: str, layer: str) -> str:
        n = nodes[f"transformer/{layer}/Conv2D"]
        k = w[n["input"][1]].transpose(3, 2, 0, 1)
        pad = nodes[n["input"][0]]
        if pad["op"] != "Pad" or _padding(n) != "VALID":
            raise ValueError(f"{layer}: unexpected padding")
        p = w[pad["input"][1]]
        x = g.op("Pad", [x, g.const(layer + "/pads", np.array(
            [0, 0, p[1][0], p[2][0], 0, 0, p[1][1], p[2][1]], np.int64))], layer + "/pad",
            mode="constant")
        return g.op("Conv", [x, g.const(layer + "/w", k)], layer + "/conv", strides=_ints(n, "strides"))

    def style_source(name: str) -> tuple:
        while nodes[name]["op"] in ("ExpandDims", "Squeeze"):
            name = nodes[name]["input"][0]
        bias = nodes[name]
        return w[nodes[bias["input"][0]]["input"][1]].transpose(3, 2, 0, 1)[:, :, 0, 0], w[bias["input"][1]]

    def styled(x: str, layer: str) -> str:
        bn = f"transformer/{layer}/StyleNorm/batchnorm/"
        style_params[layer + "/scale"] = style_source(nodes[bn + "mul"]["input"][1])
        style_params[layer + "/bias"] = style_source(nodes[bn + "sub"]["input"][0])
        eps = float(w[nodes[bn + "add"]["input"][1]])
        channels = len(style_params[layer + "/scale"][1])
        blank = np.zeros(channels, np.float32)
        return g.op("InstanceNormalization",
                    [x, g.const(layer + "/scale", blank), g.const(layer + "/bias", blank)],
                    layer + "/norm", epsilon=eps)

    # The network pads with zeros, which paints a faint frame around the image.
    # Mirror the photo's edges first and cut that margin off again at the end.
    m = 16
    x = g.op("Pad", ["input1", g.const("margin", np.array([0, 0, m, m, 0, 0, m, m], np.int64))],
             "padded", mode="reflect")
    x = g.op("Div", [x, g.const("k255", np.float32(255))], "unit")
    for i in (1, 2, 3):
        layer = f"contract/conv{i}"
        x = conv(x, layer)
        bn = nodes[f"transformer/{layer}/BatchNorm/FusedBatchNorm"]
        x = g.op("BatchNormalization", [x, *batchnorm_inputs(g, layer, bn, w)], layer + "/bn",
                 epsilon=bn["attr"]["epsilon"]["f"])
        x = g.op("Relu", [x], layer + "/relu")
    for i in range(1, 6):
        r = f"residual/residual{i}"
        y = g.op("Relu", [styled(conv(x, r + "/conv1"), r + "/conv1")], r + "/relu")
        x = g.op("Add", [x, styled(conv(y, r + "/conv2"), r + "/conv2")], r + "/add")
    for i in (1, 2, 3):
        layer = f"expand/conv{i}"
        if i < 3:
            x = g.op("Resize", [x, g.const(layer + "/roi", np.zeros(0, np.float32)),
                                g.const(layer + "/scales", np.array([1, 1, 2, 2], np.float32))],
                     layer + "/up", mode="nearest", nearest_mode="floor",
                     coordinate_transformation_mode="asymmetric")
        x = styled(conv(x, layer + "/conv"), layer + "/conv")
        x = g.op("Relu" if i < 3 else "Sigmoid", [x], layer + "/act")
    x = g.op("Mul", [x, "k255"], "framed")
    g.op("Slice", [x, g.const("crop/starts", np.array([m, m], np.int64)),
                   g.const("crop/ends", np.array([-m, -m], np.int64)),
                   g.const("crop/axes", np.array([2, 3], np.int64))], "output1")
    return g.model("magenta_transfer", [1, 3, 224, 224], [1, 3, 224, 224]), style_params


def style_values(vector: np.ndarray, style_params: dict[str, tuple]) -> np.ndarray:
    """All scales and biases for one style, concatenated in STYLED order."""
    return np.concatenate([
        weights @ vector + bias
        for layer in STYLED for weights, bias in
        (style_params[layer + "/scale"], style_params[layer + "/bias"])
    ]).astype(np.float32)


def load_painting(path: Path, side: int = 256) -> np.ndarray:
    """Centre-crop to a square and scale to the size the style net was trained on."""
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"cannot read {path}")
    h, w = img.shape[:2]
    s = min(h, w)
    img = img[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    img = cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)
    return (img[:, :, ::-1].transpose(2, 0, 1)[None] / 255.0).astype(np.float32)


def main() -> int:
    import onnxruntime as ort

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("magenta", type=Path, help="clone of arbitrary-image-stylization-tfjs")
    ap.add_argument("paintings", type=Path, help="folder of <style-key>.jpg/.png files")
    ap.add_argument("--out", type=Path, default=ASSETS)
    args = ap.parse_args()

    transfer, params = convert_transfer_net(args.magenta / "saved_model_transformer_js")
    style_net = convert_style_net(args.magenta / "saved_model_style_inception_js")
    sess = ort.InferenceSession(style_net.SerializeToString(), providers=["CPUExecutionProvider"])
    args.out.mkdir(parents=True, exist_ok=True)
    npz = args.out / "styles.npz"
    styles = dict(np.load(npz)) if npz.is_file() else {}
    for p in sorted(args.paintings.iterdir()):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            vector = sess.run(None, {"input1": load_painting(p)})[0].reshape(100)
            styles[p.stem] = style_values(vector, params)
            print(f"  {p.stem}")
    onnx.save(transfer, str(args.out / "magenta-transfer.onnx"))
    np.savez(npz, **styles)
    print(f"wrote {len(styles)} styles to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
