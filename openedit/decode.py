"""Photo file -> float32 HxWx3 sRGB-encoded (0..1). Run this file for a self-check on samples.

RAW via LibRaw `dcraw_emu`; Samsung Expert RAW (JPEG XL, linear DNG) via `djxl` + DNG colour tags;
JPEG/PNG/TIFF via Pillow (ICC -> sRGB, EXIF rotation).
"""
import io
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps

RAW_EXT = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
HEIC_EXT = {".heic", ".heif"}
PHOTO_EXT = RAW_EXT | IMG_EXT | HEIC_EXT

# XYZ(D50) -> linear sRGB (Bradford adapted, Lindbloom)
XYZ50_TO_SRGB = np.array([[3.1338561, -1.6168667, -0.4906146],
                          [-0.9787684, 1.9161415, 0.0334540],
                          [0.0719453, -0.2289914, 1.4052427]], np.float32)


# ------------------------------------------------------------------ tiny TIFF reader (PIL cannot open DNG)
_SZ = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8}
_FM = {1: "B", 3: "H", 4: "I", 6: "b", 7: "B", 8: "h", 9: "i", 11: "f", 12: "d", 13: "I", 16: "Q"}


def tiff_ifds(b):
    """All IFDs (including SubIFDs) of a TIFF/DNG as a list of {tag: tuple}. Rationals stay flat (num, den, ...)."""
    e = "<" if b[:2] == b"II" else ">"
    out, todo = [], [struct.unpack_from(e + "I", b, 4)[0]]
    while todo:
        o = todo.pop()
        if not o:
            continue
        n = struct.unpack_from(e + "H", b, o)[0]
        t = {}
        for i in range(n):
            tag, typ, cnt = struct.unpack_from(e + "HHI", b, o + 2 + 12 * i)
            p = o + 10 + 12 * i
            if _SZ.get(typ, 1) * cnt > 4:
                p = struct.unpack_from(e + "I", b, p)[0]
            if typ in _FM:
                t[tag] = struct.unpack_from(e + str(cnt) + _FM[typ], b, p)
            elif typ == 5:
                t[tag] = struct.unpack_from(e + str(2 * cnt) + "I", b, p)
            elif typ == 10:
                t[tag] = struct.unpack_from(e + str(2 * cnt) + "i", b, p)
            else:
                t[tag] = b[p:p + cnt]
        out.append(t)
        todo += list(t.get(330, ()))
        nxt = struct.unpack_from(e + "I", b, o + 2 + 12 * n)[0]
        if nxt:
            todo.append(nxt)
    return out


def _rat(v):
    return np.array(v[0::2], np.float64) / np.array(v[1::2], np.float64)


# ------------------------------------------------------------------ helpers
def srgb_encode(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def shrink(a, max_side):
    """Box-average downscale by an integer factor so the long side is <= max_side."""
    if not max_side:
        return a
    f = max(a.shape[:2]) // max_side
    if f < 2:
        return a
    h, w = a.shape[0] // f * f, a.shape[1] // f * f
    return a[:h, :w].reshape(h // f, f, w // f, f, 3).mean((1, 3), dtype=np.float32)


def read_ppm(buf):
    parts = buf.split(b"\n", 3)
    if parts[0] != b"P6":
        raise ValueError("not a PPM")
    w, h = map(int, parts[1].split())
    maxv = int(parts[2])
    return np.frombuffer(parts[3], ">u2" if maxv > 255 else "u1").reshape(h, w, 3).astype(np.float32) / maxv


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, timeout=600, **kw)


ILLUM_CCT = {17: 2856.0, 21: 6504.0, 20: 5503.0, 19: 6774.0, 18: 4874.0, 23: 5003.0}  # EXIF LightSource codes


def _mat(root, main, tag):
    v = root.get(tag) or main.get(tag)
    return _rat(v).reshape(3, 3) if v else None


def _xy_to_cct(x, y):  # McCamy approximation
    n = (x - 0.3320) / (0.1858 - y)
    return 449 * n ** 3 + 3525 * n ** 2 + 6823.3 * n + 5520.33


def dng_forward_matrix(root, main, neutral):
    """Camera-neutral -> XYZ D50, interpolating the DNG's two calibration matrices by scene colour temperature
    (DNG spec: iterate CCT from the as-shot neutral, blend in mired space). Falls back to one matrix."""
    fm1, fm2 = _mat(root, main, 50964), _mat(root, main, 50965)
    cm1, cm2 = _mat(root, main, 50721), _mat(root, main, 50722)
    l1, l2 = root.get(50778, main.get(50778, (21,)))[0], root.get(50779, main.get(50779, (17,)))[0]
    t1, t2 = ILLUM_CCT.get(l1), ILLUM_CCT.get(l2)
    if fm1 is None:
        return None
    if fm2 is None or cm1 is None or cm2 is None or not (t1 and t2) or t1 == t2:
        return fm1
    lo, hi = (t1, t2) if t1 < t2 else (t2, t1)
    cl, ch = (cm1, cm2) if t1 < t2 else (cm2, cm1)  # cl = low-temperature (A), ch = high (D65)
    fl, fh = (fm1, fm2) if t1 < t2 else (fm2, fm1)

    def weight(cct):  # 1 -> low-temperature matrix, 0 -> high-temperature matrix
        return float(np.clip((1 / cct - 1 / hi) / (1 / lo - 1 / hi), 0, 1))
    w = 0.5
    for _ in range(20):
        cm = w * cl + (1 - w) * ch
        xyz = np.linalg.inv(cm) @ neutral
        x, y = xyz[0] / xyz.sum(), xyz[1] / xyz.sum()
        w2 = weight(_xy_to_cct(x, y))
        if abs(w2 - w) < 1e-4:
            break
        w = w2
    return w * fl + (1 - w) * fh


# ------------------------------------------------------------------ decoders
def decode_jxl_dng(path, max_side=None):
    """Samsung Expert RAW: linear 16-bit RGB stored as one JPEG XL stream in a DNG SubIFD."""
    b = Path(path).read_bytes()
    ifds = tiff_ifds(b)
    main = next(t for t in ifds if t.get(259) == (52546,))
    if 273 not in main:
        raise ValueError("JPEG XL DNG with tiles is not supported yet")
    off, ln = main[273][0], main[279][0]
    root = ifds[0]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "x.jxl").write_bytes(b[off:off + ln])
        r = run(["djxl", f"{d}/x.jxl", f"{d}/x.ppm", "--bits_per_sample=16"])
        if r.returncode:
            raise ValueError("djxl failed: " + r.stderr.decode(errors="replace")[-200:])
        lin = read_ppm((Path(d) / "x.ppm").read_bytes())
    wl = float(main.get(50717, (65535,))[0])
    bl = np.array(main.get(50714, (0,)), np.float32).mean() / wl
    lin = shrink(np.clip((lin * 65535 / wl - bl) / (1 - bl), 0, None), max_side)  # linear, camera RGB
    neutral = _rat(root.get(50728, main.get(50728, (1, 1, 1, 1, 1, 1))))
    lin = lin / neutral.astype(np.float32)
    fm = dng_forward_matrix(root, main, neutral)
    if fm is not None:
        m = XYZ50_TO_SRGB @ fm
        m = m / (m @ np.ones(3))[:, None]  # keep neutrals neutral
        lin = lin @ m.T.astype(np.float32)
    be = root.get(50730, main.get(50730))
    if be:
        lin = lin * 2.0 ** (be[0] / be[1])
    img = srgb_encode(lin)
    orient = root.get(274, (1,))[0]
    return np.rot90(img, {3: 2, 6: -1, 8: 1}.get(orient, 0)).copy()


def decode_raw(path, max_side=None):
    # -w camera WB, -W no highlight auto-clip, -6 16-bit, -o 1 sRGB, -g sRGB gamma, -Z - to stdout
    r = run(["dcraw_emu", "-w", "-W", "-6", "-o", "1", "-g", "2.4", "12.92", "-Z", "-", str(path)])
    if not r.stdout.startswith(b"P6"):
        raise ValueError("LibRaw could not decode this file: " + r.stderr.decode(errors="replace")[-200:])
    return shrink(read_ppm(r.stdout), max_side)


def decode_image(path, max_side=None):
    im = ImageOps.exif_transpose(Image.open(path))
    icc = im.info.get("icc_profile")
    im = im.convert("RGB")
    if icc:
        try:
            im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                           ImageCms.createProfile("sRGB"))
        except ImageCms.PyCMSError:
            pass
    if max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return np.asarray(im, np.float32) / 255


def heic_to_png(path):
    """HEIC/HEIF -> cached PNG via libheif's CLI (heif-convert; rotation applied, ICC kept). Pillow has no HEIC reader by default."""
    import hashlib, shutil, subprocess
    path = Path(path)
    cache = Path.home() / ".cache" / "openedit" / "heic"
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / (hashlib.sha1(f"{path.resolve()}{path.stat().st_mtime_ns}".encode()).hexdigest()[:16] + ".png")
    if not out.exists():
        tool = shutil.which("heif-dec") or shutil.which("heif-convert")
        if not tool:
            raise ValueError("HEIC needs libheif: sudo pacman -S libheif")
        r = subprocess.run([tool, str(path), str(out)], capture_output=True, text=True)
        if r.returncode or not out.exists():  # multi-image files are written as name-1.png etc.
            alt = sorted(cache.glob(out.stem + "-*.png"))
            if not alt:
                raise ValueError("could not decode HEIC: " + (r.stderr or r.stdout)[-200:])
            alt[0].rename(out)
    return out


def decode(path, max_side=None):
    p = Path(path)
    ext = p.suffix.lower()
    if ext in HEIC_EXT:
        return decode_image(heic_to_png(p), max_side)
    if ext in IMG_EXT:
        return decode_image(p, max_side)
    if ext == ".dng":
        try:
            if any(t.get(259) == (52546,) for t in tiff_ifds(p.read_bytes())):
                return decode_jxl_dng(p, max_side)
        except (struct.error, StopIteration):
            pass
    if ext in RAW_EXT:
        return decode_raw(p, max_side)
    raise ValueError(f"unsupported file type {ext}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "samples"
    out = Path(tempfile.gettempdir()) / "openedit_decode_check"
    out.mkdir(exist_ok=True)
    files = sorted(p for p in list(root.glob("*")) + list((root / "downloads").glob("*")) if p.suffix.lower() in RAW_EXT)
    for p in files:
        a = decode(p, 1000)
        assert a.ndim == 3 and a.shape[2] == 3 and 0 <= a.min() and a.max() <= 1
        Image.fromarray((a * 255 + .5).astype("u1")).save(out / (p.stem + ".jpg"), quality=90)
        print(f"ok {p.name:32s} {a.shape[1]}x{a.shape[0]} median={np.median(a):.2f}")
    print("previews in", out)
