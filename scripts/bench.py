#!/usr/bin/env python3
"""Time each available ONNX Runtime provider at a few resolutions.

    uv run python scripts/bench.py [--style starry-night] [--runs 5]

Paste the table into the README after running it on the MacBook.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

try:
    from artcam import camera, stylize
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from artcam import camera, stylize


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", default="starry-night")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--sizes", default="256,384,512,1080")
    args = ap.parse_args()

    import onnxruntime as ort
    avail = ort.get_available_providers()
    providers = [p for p in stylize.PROVIDER_PREFERENCE if p in avail]
    frame = camera.demo_frame(1080, 1920)
    print(f"onnxruntime {ort.__version__}; providers: {', '.join(providers)}")
    print(f"{'provider':28s} {'size':>6s} {'first (s)':>10s} {'median (ms)':>12s}")
    for prov in providers:
        chain = [prov] if prov == "CPUExecutionProvider" else [prov, "CPUExecutionProvider"]
        s = stylize.Stylizer(providers=chain)
        for size in (int(v) for v in args.sizes.split(",")):
            t = time.perf_counter()
            s.run(frame, args.style, size)            # includes session build / compile
            first = time.perf_counter() - t
            times = []
            for _ in range(args.runs):
                s.run(frame, args.style, size)
                times.append(s.last_seconds)
            print(f"{s.last_provider:28s} {size:6d} {first:10.2f} {np.median(times) * 1000:12.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
