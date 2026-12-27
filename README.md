# ArtCam

A desktop webcam photo booth: live preview, pick a style, capture, and get a
painted version of the photo in about a second. Everything runs on your own
machine with ONNX Runtime. No cloud API is used.

![The ArtCam window: a photo of a cat, and below it the same photo painted in the style of The Great Wave](docs/screenshot.jpg)

Photo: Stefan van der Walt, CC0.

A new app inspired by my 2016 ArtCam project, which used the DeepArt.io API.
That API no longer exists.

Stack: Python 3.12, PySide6 (Qt 6), OpenCV, ONNX Runtime (CoreML on Apple
Silicon, CPU elsewhere), uv.

## Quick start (macOS, Apple Silicon)

```bash
# 1. Install uv (once)
curl -LsSf https://astral.sh/uv/install.sh | sh     # or: brew install uv

# 2. Get the code and install dependencies (uv fetches Python 3.12 itself)
git clone https://github.com/katekuehl/artcam-desktop.git
cd artcam-desktop
uv sync

# 3. Optional: download the Udnie style now (~6.7 MB). The rest are bundled.
uv run python scripts/fetch_models.py

# 4. Run
uv run artcam
```

**Camera permission (macOS):** the first run asks for camera access *for the
app you launched it from* (Terminal, iTerm, or VS Code), not for ArtCam
itself. If you clicked "Don't Allow", or the preview says it cannot open the
camera, go to **System Settings > Privacy & Security > Camera**, switch on
Terminal (or VS Code), quit and reopen that terminal, and run `uv run artcam`
again.

To check which accelerator is used, look at the status bar after a capture
(for example "0.15 s on CoreMLExecutionProvider"). To compare CoreML with CPU:

```bash
uv run python scripts/bench.py          # prints a table; paste it below
uv run artcam --provider cpu            # force CPU
```

## Windows

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
git clone https://github.com/katekuehl/artcam-desktop.git
cd artcam-desktop
uv sync
uv run python scripts/fetch_models.py
uv run artcam
```

Windows asks for camera access under **Settings > Privacy & security > Camera**
("Let desktop apps access your camera" must be on). For GPU inference, swap
the CPU runtime for DirectML (untested):
`uv pip uninstall onnxruntime` then `uv pip install onnxruntime-directml`.

## Linux

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/katekuehl/artcam-desktop.git
cd artcam-desktop
uv sync
uv run python scripts/fetch_models.py
uv run artcam
```

Your user needs access to `/dev/video*` (usually the `video` group:
`sudo usermod -aG video $USER`, then log out and in). On a minimal system Qt
may need `libxcb-cursor0` (Debian/Ubuntu) to show the window.

## Using it

* **Style** picks one of the seven styles. Hover for the artwork it encodes.
* **Size** is the longest side used for the capture (512 px is fast; "Full"
  uses the camera's full resolution and is slowest). The result is always
  shown and saved at the camera's resolution.
* **Live stylize** runs the chosen style on the preview at about 320 px.
  Frames are dropped if the model is slower than the camera.
* **Camera** picks the device index (0 is usually the built-in camera).
* **Capture** (or Space) stylizes the current frame in a background thread.
  Before and After appear side by side.
* **Save** (or Cmd/Ctrl+S) writes `YYYYMMDD-HHMMSS_orig.png` and
  `YYYYMMDD-HHMMSS_<style>.png` to `~/Pictures/ArtCam` (change with
  **Folder...**).
* No webcam? `uv run artcam --image some_photo.jpg` uses a still image as a
  fake camera.

Settings are kept in a small JSON file in the platform config folder (on
macOS `~/Library/Application Support/ArtCam/settings.json`).

## Styles and licences

Every style comes from an artwork that is out of copyright.

| Style | Artwork | Model |
|---|---|---|
| Starry Night | *The Starry Night*, Vincent van Gogh, 1889 | bundled |
| Great Wave | *The Great Wave off Kanagawa*, Katsushika Hokusai, c. 1831 | bundled |
| The Scream | *The Scream*, Edvard Munch, 1893 | bundled |
| Composition VII | *Composition VII*, Wassily Kandinsky, 1913 | bundled |
| Night Café | *The Night Café*, Vincent van Gogh, 1888 | bundled |
| Edtaonisl | *Edtaonisl*, Francis Picabia, 1913 | bundled |
| Udnie | *Udnie*, Francis Picabia, 1913 | downloaded |

* **Bundled styles** use the transfer network from Google Magenta's arbitrary
  image stylization model, converted to ONNX from
  [reiinakano/arbitrary-image-stylization-tfjs](https://github.com/reiinakano/arbitrary-image-stylization-tfjs)
  (Apache-2.0; see `src/artcam/assets/`). One 6.7 MB model serves all of them.
  They work offline.
* **Udnie** is a "fast neural style" model from the ONNX Model Zoo, trained
  with the PyTorch examples TransformerNet (BSD-3-Clause; its Hugging Face card
  says Apache-2.0). It is downloaded from Hugging Face, with GitHub as a
  fallback, and checked against a pinned SHA-256. It is stored in the user
  cache dir (macOS `~/Library/Caches/ArtCam/models`; override with
  `ARTCAM_MODELS_DIR`). The app also downloads it the first time you pick it.

**Add your own painting:** follow the steps at the top of
`scripts/build_styles.py`. Any image works; only use ones you have the rights to.

The models are stored with a fixed 224x224 input. At load time ArtCam
rewrites the input shape (in memory, with the `onnx` package) to the size it
needs, so any resolution works. Sides are rounded to multiples of 4.

## Development

```bash
uv sync                       # includes pytest (dev group)
uv run ruff check .           # lint
uv run pytest -q              # unit + headless GUI tests
uv run pytest -q --cov        # same, with coverage (must stay above 90%)
```

The Udnie tests are skipped until `scripts/fetch_models.py` has run.
GUI tests use `QT_QPA_PLATFORM=offscreen` and a fake camera, so no webcam or
display is needed.

Layout:

```
src/artcam/
  app.py         Qt main window, entry point `artcam`
  camera.py      CameraWorker (QThread), OpenCVCamera, FakeCamera
  inference.py   InferenceWorker (QThread): capture queue + one-slot preview
  stylize.py     ONNX Runtime wrapper, provider choice, pre/post-processing
  models.py      style registry, bundled styles, download with mirror fallback
  assets/        bundled style model, painting values and licence
  storage.py     save before/after PNGs
  settings.py    JSON settings
scripts/       fetch_models.py, bench.py, build_styles.py
packaging/       PyInstaller spec (Linux build tested; macOS/Windows not yet)
tests/
  reference/     expected output per style
.github/         runs the linter, and the tests on macOS, Windows and Linux
```

## Benchmarks

Fill in from `uv run python scripts/bench.py` on the MacBook.

| Provider | 256 px | 512 px | 1080 px |
|---|---|---|---|
| CoreML | | | |
| CPU | | | |
