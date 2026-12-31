"""Everything that is not a global colour change: local masks, spatial "pop" effects, straighten and crop.

Order: global grade -> masked adjustments -> background blur, clarity, sharpen, glow, halation -> straighten, crop.
Mask and crop coordinates are fractions (0..1) of the original, uncropped frame; blur radii are fractions of its long side.
"""
import numpy as np
from PIL import Image

from .matte import box
from .recipe import LUMA, MASK_KEYS, grade, sanitize

SPATIAL = ("clarity", "sharpen", "glow", "halation", "bg_blur")


def needs_matte(r):
    r = sanitize(r)
    return r["bg_blur"] > 0 or any(m["type"] in ("subject", "background") for m in r.get("masks", []))


def blur(a, sigma):
    """Gaussian-like blur (3 box passes) of HxW or HxWx3; works on a downscaled copy when sigma is large."""
    if sigma < 0.5:
        return a
    h, w = a.shape[:2]
    k = max(1, int(sigma // 4))
    planes = [a] if a.ndim == 2 else [a[..., c] for c in range(a.shape[2])]
    out = []
    for p in planes:
        p = np.ascontiguousarray(p, np.float32)
        if k > 1:
            p = np.asarray(Image.fromarray(p, "F").resize((max(w // k, 1), max(h // k, 1)), Image.Resampling.BOX), np.float32)
        rad = max(1, int(round(sigma / k)))
        for _ in range(3):
            p = box(p, rad)
        if k > 1:
            p = np.asarray(Image.fromarray(p, "F").resize((w, h), Image.Resampling.BILINEAR), np.float32)
        out.append(p)
    return out[0] if a.ndim == 2 else np.stack(out, -1)


def _smooth(e0, e1, v):
    t = np.clip((v - e0) / max(e1 - e0, 1e-4), 0, 1)
    return t * t * (3 - 2 * t)


def mask_array(m, h, w, matte=None):
    """One sanitised mask -> HxW weight 0..1, or None when it needs a matte that is not there."""
    kind = m["type"]
    if kind in ("subject", "background"):
        if matte is None:
            return None
        a = matte if kind == "subject" else 1 - matte
    else:
        v, u = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = (u + .5) / w, (v + .5) / h
        if kind == "radial":
            d = np.hypot((u - m["x"]) / m["rx"], (v - m["y"]) / m["ry"])
            a = 1 - _smooth(1 - m["feather"], 1 + m["feather"], d)
        else:  # linear: full effect at (x, y), fading to none at (x2, y2)
            dx, dy = (m["x2"] - m["x"]) * w, (m["y2"] - m["y"]) * h
            t = ((u - m["x"]) * w * dx + (v - m["y"]) * h * dy) / max(dx * dx + dy * dy, 1e-4)
            a = 1 - _smooth(0, 1, t)
    return (1 - a if m["invert"] else a).astype(np.float32)


def local_and_spatial(x, r, matte=None):
    """x: globally graded float image -> masks and pop effects applied."""
    h, w = x.shape[:2]
    side = max(h, w)
    for m in r.get("masks", []):
        adj = {k: m[k] for k in MASK_KEYS if m.get(k)}
        a = mask_array(m, h, w, matte)
        if adj and a is not None:
            x = x + (grade(x, adj) - x) * a[..., None]
    if r["bg_blur"] and matte is not None:
        bg = np.clip(1 - matte * 1.15, 0, 1)[..., None]  # keep the subject's own colour out of the blurred background
        s = r["bg_blur"] * 0.018 * side
        soft = blur(x * bg, s) / np.maximum(blur(bg[..., 0], s), 1e-3)[..., None]
        x = x * matte[..., None] + np.clip(soft, 0, 1) * (1 - matte[..., None])
    if r["clarity"]:
        L = x @ LUMA
        x = x + (r["clarity"] * 0.7 * (L - blur(L, 0.016 * side)) * (1 - (2 * L - 1) ** 4))[..., None]
    if r["sharpen"]:
        L = x @ LUMA
        x = x + (r["sharpen"] * 1.1 * (L - blur(L, max(0.0012 * side, 1))))[..., None]
    x = np.clip(x, 0, 1)
    if r["glow"]:
        hi = x * np.clip((x @ LUMA - 0.55) / 0.35, 0, 1)[..., None]
        x = 1 - (1 - x) * (1 - r["glow"] * 0.8 * blur(hi, 0.022 * side))
    if r["halation"]:
        hi = blur(np.clip((x @ LUMA - 0.72) / 0.28, 0, 1), 0.008 * side)
        x = 1 - (1 - x) * (1 - r["halation"] * hi[..., None] * np.array([0.55, 0.2, 0.05], np.float32))
    return np.clip(x, 0, 1).astype(np.float32)


def crop_box(w, h, r):
    """(rotation degrees, pixel box in the straightened frame). Straightening trims the empty corners first."""
    ang = r["angle"]
    x0, y0, bw, bh = 0.0, 0.0, float(w), float(h)
    if ang:
        a = abs(np.radians(ang))
        s = min(w / (w * np.cos(a) + h * np.sin(a)), h / (w * np.sin(a) + h * np.cos(a)))  # same aspect, no black corners
        bw, bh = w * s, h * s
        x0, y0 = (w - bw) / 2, (h - bh) / 2
    cx, cy, cw, ch = r.get("crop", (0, 0, 1, 1))
    left, top = int(round(x0 + cx * bw)), int(round(y0 + cy * bh))
    return ang, (left, top, left + max(int(round(cw * bw)), 2), top + max(int(round(ch * bh)), 2))


def geometry(x, r):
    r = sanitize(r)
    if not r["angle"] and "crop" not in r:
        return x
    h, w = x.shape[:2]
    ang, (l, t, rt, b) = crop_box(w, h, r)
    if ang:  # positive angle rotates the picture clockwise
        x = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(x[..., c]), "F").rotate(
            -ang, Image.Resampling.BICUBIC), np.float32) for c in range(3)], -1)
    return np.clip(x[t:b, l:rt], 0, 1)


def apply(x, r, matte=None, log_lut=None, crop=True):
    """Full-frame float image -> graded, masked, popped and (unless crop=False) straightened/cropped."""
    r = sanitize(r)
    h = x.shape[0]
    out = np.empty(x.shape, np.float32)
    for y in range(0, h, 512):  # global grade in strips to bound memory
        out[y:y + 512] = grade(x[y:y + 512], r, log_lut)
    if r.get("masks") or any(r[k] for k in SPATIAL):
        out = local_and_spatial(out, r, matte)
    return geometry(out, r) if crop else out


if __name__ == "__main__":
    img = np.random.default_rng(0).random((90, 120, 3), dtype=np.float32) * 0.6 + 0.2
    assert np.allclose(apply(img, {}), img, atol=2e-4), "no recipe = identity"
    left = {"masks": [{"type": "linear", "x": 0.0, "y": 0.5, "x2": 0.6, "y2": 0.5, "exposure": 1}]}
    o = apply(img, left)
    assert o[:, :10].mean() > img[:, :10].mean() + 0.1 and np.allclose(o[:, 90:], img[:, 90:], atol=2e-4)
    spot = apply(img, {"masks": [{"type": "radial", "x": .5, "y": .5, "rx": .2, "ry": .2, "exposure": -2, "invert": True}]})
    assert abs(spot[45, 60] - img[45, 60]).max() < 2e-3 and spot[0, 0].mean() < img[0, 0].mean() - 0.1
    assert apply(img, {"crop": [0.25, 0, 0.5, 1]}).shape == (90, 60, 3)
    ang = apply(img, {"angle": 5})
    assert ang.shape[0] < 90 and abs(ang.shape[1] / ang.shape[0] - 120 / 90) < 0.05
    m = np.zeros((90, 120), np.float32)
    m[30:60, 40:80] = 1
    b = apply(img, {"bg_blur": 1}, matte=m)
    assert b[:20].std() < img[:20].std() * 0.7 and np.allclose(b[40:50, 50:70], img[40:50, 50:70], atol=2e-3)
    for k in SPATIAL[:4]:
        assert apply(img, {k: 0.8}).shape == img.shape
    assert needs_matte({"bg_blur": .5}) and not needs_matte(left)
    print("ok: identity, linear/radial masks, crop, straighten, background blur, effects")
