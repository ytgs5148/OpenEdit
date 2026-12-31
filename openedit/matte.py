"""Subject cut-out (matte) with a small ONNX model. Optional: needs `onnxruntime` and a model file from the rembg project
(github.com/danielgatis/rembg releases) in ~/.local/share/openedit/models/. Without them, subject masks are simply off.
Install with `./openedit.sh --cutout` (both models, 222 MB; the better one is used) or `--cutout --small` (44 MB only).
"""
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image

DIR = Path.home() / ".local" / "share" / "openedit" / "models"
# name: (input size, mean, std). First one present wins; OPENEDIT_MATTE picks another.
MODELS = {"isnet-general-use": (1024, 0.5, 1.0), "silueta": (320, np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225]))}
_LOCK, _SESS = threading.Lock(), {}


def model_name():
    want = os.environ.get("OPENEDIT_MATTE")
    order = [want] if want in MODELS else list(MODELS)
    return next((n for n in order if (DIR / f"{n}.onnx").exists()), None)


def available():
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return model_name() is not None


URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
SHA256 = {"silueta": "75da6c8d2f8096ec743d071951be73b4a8bc7b3e51d9a6625d63644f90ffeedb",
          "isnet-general-use": "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a"}


def install(big=True):
    """pip-installs onnxruntime if missing and downloads the model(s), refusing any file whose checksum differs."""
    import hashlib
    import subprocess
    import sys
    import urllib.request
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        pip = [sys.executable, "-m", "pip", "install", "onnxruntime"]
        if sys.prefix == sys.base_prefix and Path(sys.base_prefix, "bin").parts[:2] == ("/", "usr"):
            pip += ["--user", "--break-system-packages"]  # Arch's system Python
        subprocess.run(pip, check=True)
    DIR.mkdir(parents=True, exist_ok=True)
    for name in ["silueta"] + (["isnet-general-use"] if big else []):
        dest = DIR / f"{name}.onnx"
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == SHA256[name]:
            print("already there:", name)
            continue
        print("downloading", name, "...", flush=True)
        data = urllib.request.urlopen(URL + name + ".onnx", timeout=600).read()
        if hashlib.sha256(data).hexdigest() != SHA256[name]:
            raise SystemExit(f"{name}: checksum mismatch, nothing saved")
        dest.write_bytes(data)
    print("subject cut-out ready")


def release():
    """Drop loaded models: the better one holds about 1 GB, which a phone needs for the video encode."""
    with _LOCK:
        _SESS.clear()


def box(a, r):
    """Mean filter of a 2-D array with radius r (cumulative sums, edges replicated)."""
    for axis in (0, 1):
        pad = [(r + 1, r) if i == axis else (0, 0) for i in range(2)]
        c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float64)
        n = a.shape[axis]
        a = ((c.take(range(2 * r + 1, 2 * r + 1 + n), axis) - c.take(range(n), axis)) / (2 * r + 1)).astype(np.float32)
    return a


def refine(m, x, r, eps=1e-3):
    """Guided filter: pulls a soft low-resolution matte onto the real edges of the image."""
    g = x.mean(-1)
    mg, mm = box(g, r), box(m, r)
    a = (box(g * m, r) - mg * mm) / (box(g * g, r) - mg * mg + eps)
    return np.clip(box(a, r) * g + box(mm - a * mg, r), 0, 1)


def matte(x, name=None):
    """x: HxWx3 float 0..1 -> HxW float matte, 1 = subject."""
    import onnxruntime as ort
    name = name or model_name()
    size, mean, std = MODELS[name]
    with _LOCK:
        if name not in _SESS:
            _SESS[name] = ort.InferenceSession(str(DIR / f"{name}.onnx"), providers=["CPUExecutionProvider"])
        sess = _SESS[name]
    h, w = x.shape[:2]
    im = Image.fromarray((np.clip(x, 0, 1) * 255 + .5).astype("u1")).resize((size, size), Image.Resampling.BILINEAR)
    a = np.asarray(im, np.float32) / 255
    a = ((a / max(float(a.max()), 1e-5) - mean) / std).astype(np.float32).transpose(2, 0, 1)[None]
    out = sess.run(None, {sess.get_inputs()[0].name: a})[0][0, 0]
    out = (out - out.min()) / max(float(out.max() - out.min()), 1e-5)
    m = np.asarray(Image.fromarray(out.astype(np.float32), "F").resize((w, h), Image.Resampling.BILINEAR), np.float32)
    return refine(np.clip(m, 0, 1), x, max(2, max(h, w) // 200))


if __name__ == "__main__":
    ramp = np.zeros((40, 60), np.float32)
    ramp[:, 30:] = 1
    assert abs(float(box(ramp, 3).mean()) - 0.5) < 0.02 and box(np.ones((9, 9), np.float32), 4).min() > 0.999
    import sys
    if "--install" in sys.argv:
        install("--small" not in sys.argv)
    else:
        print("ok: filters; model:", model_name() if available() else "not installed")
