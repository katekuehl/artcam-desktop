#!/usr/bin/env python3
"""Download and verify the styles that are not bundled (currently just Udnie).

    uv run python scripts/fetch_models.py            # everything
    uv run python scripts/fetch_models.py udnie      # just one
    uv run python scripts/fetch_models.py --list     # show status

Models go to the user cache dir (override with --dir or ARTCAM_MODELS_DIR).
Each file is checked against the SHA-256 recorded in src/artcam/models.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from artcam import models
except ImportError:  # running without `uv sync`/install
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from artcam import models


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("styles", nargs="*", help=f"subset of: {', '.join(models.STYLES)}")
    ap.add_argument("--dir", type=Path, help="target directory")
    ap.add_argument("--list", action="store_true", help="list styles and whether they are installed")
    args = ap.parse_args(argv)

    bad = [s for s in args.styles if s not in models.STYLES]
    if bad:
        ap.error(f"unknown style(s): {', '.join(bad)}")
    directory = args.dir or models.models_dir()

    if args.list:
        print(f"Model dir: {directory}")
        for k, spec in models.STYLES.items():
            ok = models.is_installed(k, directory, verify=True)
            print(f"  {k:14s} {'installed' if ok else 'missing  '}  {spec.artwork}")
        print(f"\nLicense: {models.LICENSE_NOTE}")
        return 0

    print(f"Model dir: {directory}")
    results = models.ensure_all(args.styles or None, directory)
    failed = {k: v for k, v in results.items() if isinstance(v, Exception)}
    for k, v in results.items():
        print(f"  {k:14s} {'FAILED: ' + str(v) if k in failed else 'ok  ' + str(v)}")
    print(f"\nLicense: {models.LICENSE_NOTE}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
