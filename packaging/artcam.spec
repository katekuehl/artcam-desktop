# PyInstaller spec (Linux build tested 2026-12-22; macOS and Windows untested). Build on each OS separately:
#   uv run --with pyinstaller pyinstaller packaging/artcam.spec
# The painting styles are bundled; Udnie is downloaded on first use.
# -*- mode: python -*-
import sys

a = Analysis(
    ["launch.py"],
    pathex=["../src"],
    datas=[("../src/artcam/assets", "artcam/assets")],
    hiddenimports=["onnx", "onnxruntime"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ArtCam", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="ArtCam")

if sys.platform == "darwin":
    # A bundled .app must declare why it uses the camera or macOS kills it on
    # first access. A signed hardened-runtime build also needs the
    # com.apple.security.device.camera entitlement.
    app = BUNDLE(
        coll,
        name="ArtCam.app",
        bundle_identifier="com.katekuehl.artcam",
        info_plist={
            "NSCameraUsageDescription": "ArtCam uses the camera to take photos that it turns into art.",
            "NSHighResolutionCapable": True,
        },
    )
