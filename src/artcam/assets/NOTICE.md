`magenta-transfer.onnx` and `styles.npz` are derived from Google Magenta's
arbitrary image stylization model, via the TensorFlow.js port at
https://github.com/reiinakano/arbitrary-image-stylization-tfjs (Apache-2.0,
see `LICENSE-magenta.txt`).

Changes: converted to ONNX, edges mirrored before styling, and the style values
precomputed from out-of-copyright paintings by `scripts/build_styles.py`. The
paintings themselves are not included.
