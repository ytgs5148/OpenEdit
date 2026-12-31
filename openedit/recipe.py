"""Recipe = flat dict of clamped numbers. `grade()` is pointwise colour (bakes exactly into a .cube for video);
`finish()` adds photo-only vignette + grain. Run this file for a self-check.
"""
import numpy as np
from PIL import Image

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
BANDS = ["red", "orange", "yellow", "green", "aqua", "blue", "magenta"]
BAND_HUE = [0, 30, 60, 120, 180, 240, 300]

# key: (lo, hi, default, what it does) — one table drives the sanitiser, the AI schema and the prompt
R = {
    "exposure": (-3, 3, 0, "stops, linear light"),
    "temp": (-1, 1, 0, "-1 cool/blue .. +1 warm/amber"),
    "tint": (-1, 1, 0, "-1 green .. +1 magenta"),
    "rolloff": (0, 1, 0, "soft highlight shoulder, 0 off .. 1 strong"),
    "contrast": (-1, 1, 0, "S-curve around mid grey"),
    "highlights": (-1, 1, 0, "negative recovers bright areas"),
    "shadows": (-1, 1, 0, "positive lifts dark areas"),
    "whites": (-1, 1, 0, "brightest tones"),
    "blacks": (-1, 1, 0, "positive = matte lifted blacks, negative = crushed"),
    "saturation": (-1, 1, 0, "global"),
    "vibrance": (-1, 1, 0, "boosts only muted colours"),
    "shadow_hue": (0, 360, 0, "degrees, tint colour in shadows"),
    "shadow_amt": (0, 1, 0, "amount"),
    "mid_hue": (0, 360, 0, "degrees, tint colour in midtones"),
    "mid_amt": (0, 1, 0, "amount"),
    "high_hue": (0, 360, 0, "degrees, tint colour in highlights"),
    "high_amt": (0, 1, 0, "amount"),
    "vignette": (0, 1, 0, "edge darkening (photo only)"),
    "grain": (0, 1, 0, "film grain (photo only)"),
    "strength": (0, 1, 1, "blend of the whole grade with the original"),
    "dehaze": (0, 1, 0, "cut atmospheric haze: deeper blacks, richer colour"),
    "clarity": (-1, 1, 0, "local contrast / texture punch; negative softens skin"),
    "sharpen": (0, 1, 0, "fine detail"),
    "glow": (0, 1, 0, "dreamy bloom around bright areas"),
    "halation": (0, 1, 0, "red-orange film halo around very bright edges"),
    "bg_blur": (0, 1, 0, "blur behind the subject (needs the subject cut-out)"),
    "angle": (-15, 15, 0, "straighten: degrees, positive turns the picture clockwise"),
}
for _b in BANDS:
    R[f"{_b}_hue"] = (-1, 1, 0, f"{_b} hue shift (+-1 = +-30 degrees)")
    R[f"{_b}_sat"] = (-1, 1, 0, f"{_b} saturation")
    R[f"{_b}_lum"] = (-1, 1, 0, f"{_b} brightness")

DEFAULT = {k: v[2] for k, v in R.items()}
MASK_TYPES = ("radial", "linear", "subject", "background")
MASK_KEYS = ("exposure", "temp", "tint", "contrast", "highlights", "shadows", "saturation", "vibrance", "dehaze")
MASK_GEOM = {"x": (-0.5, 1.5, 0.5), "y": (-0.5, 1.5, 0.5), "x2": (-0.5, 1.5, 0.5), "y2": (-0.5, 1.5, 1.0),
             "rx": (0.02, 2, 0.3), "ry": (0.02, 2, 0.3), "feather": (0, 1, 0.5)}


def sanitize(d):
    """Unknown keys dropped, non-numbers ignored, everything clamped. Always returns a full recipe.
    "crop" [x, y, w, h] and "masks" [..] are only present when they do something."""
    out: dict = dict(DEFAULT)
    d = d or {}
    for k, v in d.items():
        if k in R and _num(v):
            out[k] = float(min(R[k][1], max(R[k][0], v)))
    c = d.get("crop")
    if isinstance(c, (list, tuple)) and len(c) == 4 and all(_num(v) for v in c):
        x, y = min(max(float(c[0]), 0), 0.8), min(max(float(c[1]), 0), 0.8)
        w, h = min(max(float(c[2]), 0.2), 1 - x), min(max(float(c[3]), 0.2), 1 - y)
        if (x, y, w, h) != (0, 0, 1, 1):
            out["crop"] = [x, y, w, h]
    masks = []
    for m in d.get("masks") or []:
        if not isinstance(m, dict) or m.get("type") not in MASK_TYPES or len(masks) == 4:
            continue
        s = {"type": m["type"], "invert": m.get("invert") is True}
        for k, (lo, hi, dflt) in MASK_GEOM.items():
            s[k] = float(min(hi, max(lo, m[k]))) if _num(m.get(k)) else dflt
        for k in MASK_KEYS:
            if _num(m.get(k)) and m[k]:
                s[k] = float(min(R[k][1], max(R[k][0], m[k])))
        masks.append(s)
    if masks:
        out["masks"] = masks
    return out


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v


def json_schema():
    props: dict = {k: {"type": "number", "description": f"{v[3]} [{v[0]}..{v[1]}]"} for k, v in R.items()}
    props["crop"] = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                     "description": "[left, top, width, height] as fractions of the frame; omit to keep the framing"}
    mp: dict = {"type": {"type": "string", "enum": list(MASK_TYPES)}, "invert": {"type": "boolean"}}
    mp.update({k: {"type": "number"} for k in (*MASK_GEOM, *MASK_KEYS)})
    props["masks"] = {"type": "array", "maxItems": 4, "items": {"type": "object", "properties": mp, "required": ["type"],
                                                               "additionalProperties": False}}
    return {"type": "object", "properties": props, "additionalProperties": False}


def srgb_decode(x):
    return np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0) + 0.055) / 1.055) ** 2.4).astype(np.float32)


def srgb_encode(x):  # lower clip only: values above 1 survive until the final clip
    x = np.maximum(x, 0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def hue_rgb(deg):
    """Fully saturated colour for a hue angle, minus its luma, so adding it never changes brightness."""
    h = (deg % 360) / 60
    c = np.clip(np.abs((h + np.array([0, 4, 2])) % 6 - 3) - 1, 0, 1).astype(np.float32)
    return c - c @ LUMA


def tone_curve(L, r):
    L = np.asarray(L, np.float32)
    if r["rolloff"] > 0:  # exponential shoulder above the knee
        k = 0.85 - 0.35 * r["rolloff"]
        over = np.maximum(L - k, 0)
        L = np.where(L > k, k + (1 - k) * (1 - np.exp(-over / (1 - k))), L)
    xs = np.linspace(0, 1, 1025, dtype=np.float32)
    y = xs + r["contrast"] * (xs * xs * (3 - 2 * xs) - xs)
    y += r["shadows"] * 0.3 * xs * (1 - xs) ** 2 + r["highlights"] * 0.3 * xs * xs * (1 - xs)
    y += r["whites"] * 0.1 * xs ** 6
    lift = 0.12 * r["blacks"]
    y = lift + y * (1 - lift)
    y = np.maximum.accumulate(y)  # whatever the sliders say, the curve never inverts tones
    return np.interp(np.clip(L, 0, 1), xs, y).astype(np.float32)


def slog_decode(y):
    """Samsung Log code value -> scene linear. Constants: Samsung Log white paper (via github.com/colorjs/color-space PR 69)."""
    y = np.asarray(y, np.float32)
    return np.where(y >= 0.206561909, 10 ** ((y - 0.720504856) / 0.258984868) - 0.0003645,
                    0.016904 - 10 ** ((y + 0.24597) / -0.20942)).astype(np.float32)


def slog_encode(x):
    x = np.maximum(np.asarray(x, np.float32), -0.05)
    return np.where(x >= 0.01, 0.258984868 * np.log10(np.maximum(x, 0.01) + 0.0003645) + 0.720504856,
                    -0.20942 * np.log10(0.016904 - np.minimum(x, 0.01)) - 0.24597).astype(np.float32)


def load_cube(path):
    """.cube 3D LUT with the default 0..1 domain -> array indexed [b, g, r]."""
    rows = [ln for ln in open(path) if ln[:1] in "-.0123456789"]
    n = round(len(rows) ** (1 / 3))
    return np.array(" ".join(rows).split(), np.float32).reshape(n, n, n, 3)


def apply_cube(x, cube):
    """Trilinear 3D LUT lookup."""
    n = cube.shape[0]
    f = np.clip(x, 0, 1) * (n - 1)
    i = np.minimum(f.astype(np.int32), n - 2)
    t = f - i
    flat = cube.reshape(-1, 3)
    base = (i[..., 2] * n + i[..., 1]) * n + i[..., 0]
    out = 0
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = ((t[..., 0] if dr else 1 - t[..., 0]) * (t[..., 1] if dg else 1 - t[..., 1])
                     * (t[..., 2] if db else 1 - t[..., 2]))
                out = out + w[..., None] * flat.take(base + db * n * n + dg * n + dr, axis=0)
    return out.astype(np.float32)


def grade(x, r, log_lut=None):
    """x: HxWx3 float32 sRGB-encoded -> graded, clipped to 0..1. Pointwise (no neighbours).
    With log_lut (Samsung's Log->Rec.709 cube), x is Samsung Log: exposure/temp/tint act on the Log footage *before* the
    conversion (so highlight detail it would clip can be pulled back); everything else acts after it."""
    r = sanitize(r)
    gain = np.full(3, 2.0 ** r["exposure"], np.float32)
    if r["temp"] or r["tint"]:
        t, g = r["temp"], r["tint"]
        gain *= np.array([2 ** (0.35 * t + 0.1 * g), 2 ** (-0.25 * g), 2 ** (-0.35 * t + 0.1 * g)], np.float32)
    if log_lut is None:
        x0 = x
        x = srgb_encode(srgb_decode(x) * gain)
    else:
        x0 = apply_cube(x, log_lut) if r["strength"] < 1 else None  # "original" = the plain conversion
        x = apply_cube(slog_encode(slog_decode(x) * gain) if (gain != 1).any() else x, log_lut)
    if r["dehaze"]:  # remove a flat veil: pull the black point down, then give back a little colour
        veil = 0.07 * r["dehaze"]
        x = np.maximum(x - veil, 0) / (1 - veil)
        x = x + (x - (x @ LUMA)[..., None]) * (0.18 * r["dehaze"])
    L = x @ LUMA
    x = x + (tone_curve(L, r) - L)[..., None]
    L = x @ LUMA
    # saturation + vibrance (chroma scaling around luma)
    c = x - L[..., None]
    chroma = (x.max(-1) - x.min(-1))
    k = 1 + r["saturation"] + r["vibrance"] * (1 - np.clip(chroma * 2, 0, 1))
    x = L[..., None] + c * np.maximum(k, 0)[..., None]
    # per-hue bands
    if any(r[f"{b}_{p}"] for b in BANDS for p in ("hue", "sat", "lum")):
        x = _bands(x, r)
    # split toning
    L = np.clip(x @ LUMA, 0, 1)
    for key, w in (("shadow", (1 - L) ** 2), ("mid", 4 * L * (1 - L)), ("high", L ** 2)):
        if r[key + "_amt"]:
            x = x + (0.2 * r[key + "_amt"] * w)[..., None] * hue_rgb(r[key + "_hue"])
    x = np.clip(x, 0, 1)
    return x0 + (x - x0) * r["strength"] if r["strength"] < 1 else x


def _bands(x, r):
    a = (2 * x[..., 0] - x[..., 1] - x[..., 2]) / 2
    b = (x[..., 1] - x[..., 2]) * 0.8660254
    hue = np.degrees(np.arctan2(b, a)) % 360
    chroma = np.hypot(a, b)
    wgt = np.clip(chroma * 6, 0, 1)
    dh = ds = dl = 0
    for name, centre in zip(BANDS, BAND_HUE):
        if not (r[f"{name}_hue"] or r[f"{name}_sat"] or r[f"{name}_lum"]):
            continue  # untouched band costs nothing
        d = np.abs((hue - centre + 180) % 360 - 180)
        w = np.cos(np.clip(d / 60, 0, 1) * np.pi / 2) ** 2 * wgt
        dh = dh + w * r[f"{name}_hue"] * 30
        ds = ds + w * r[f"{name}_sat"]
        dl = dl + w * r[f"{name}_lum"] * 0.25
    L = x @ LUMA
    th = np.radians(dh)
    cs, sn = np.cos(th), np.sin(th)
    s = np.maximum(1 + ds, 0)
    a2, b2 = (a * cs - b * sn) * s, (a * sn + b * cs) * s
    m = x.mean(-1) + dl
    out = np.stack([m + 2 / 3 * a2, m - a2 / 3 + b2 / 0.8660254 / 2 * 1, m - a2 / 3 - b2 / 0.8660254 / 2 * 1], -1)
    return out + (L + dl - out @ LUMA)[..., None]


def finish(x, r, y0=0, total_h=None, seed=0):
    """Photo-only: vignette and grain on an already graded strip starting at row y0 of total_h rows."""
    r = sanitize(r)
    h, w = x.shape[:2]
    H = total_h or h
    if r["vignette"]:
        yy = (np.arange(h, dtype=np.float32) + y0) / max(H - 1, 1) * 2 - 1
        xx = np.linspace(-1, 1, w, dtype=np.float32)
        d2 = (yy[:, None] ** 2 + xx[None, :] ** 2) / 2
        x = x * (1 - r["vignette"] * 0.6 * np.clip(d2 - 0.15, 0, 1) ** 1.5 * 1.6)[..., None]
    if r["grain"]:
        k = max(1, max(w, H) // 1500)  # grain size scales with resolution
        rng = np.random.default_rng(seed + y0)
        n = rng.standard_normal((max(h // k, 1), max(w // k, 1))).astype(np.float32)
        if k > 1:
            n = np.asarray(Image.fromarray(n).resize((w, h), Image.Resampling.BILINEAR))
        L = x @ LUMA
        x = x + (n * 0.05 * r["grain"] * 4 * L * (1 - L))[..., None]
    return np.clip(x, 0, 1)


def render(x, r, strip=512, seed=0, log_lut=None):
    """Full render in row strips so a 50 MP frame stays within RAM. Returns uint8."""
    h = x.shape[0]
    out = np.empty(x.shape, np.uint8)
    for y in range(0, h, strip):
        s = finish(grade(x[y:y + strip], r, log_lut), r, y, h, seed)
        out[y:y + strip] = (s * 255 + 0.5).astype(np.uint8)
    return out


def to_cube(r, size=33, log_lut=None):
    """3D LUT text (red fastest). Grain/vignette/strength<1 handled: strength is baked in, the rest is not."""
    g = np.linspace(0, 1, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(g, g, g, indexing="ij")  # red varies fastest in memory order
    grid = np.stack([rr, gg, bb], -1).reshape(size * size, size, 3)
    out = grade(grid, r, log_lut).reshape(-1, 3)
    return f'TITLE "OpenEdit"\nLUT_3D_SIZE {size}\n' + "\n".join(f"{a:.6f} {b:.6f} {c:.6f}" for a, b, c in out) + "\n"


def to_lut_bytes(r, size=33, log_lut=None):
    """Same grid as to_cube but as raw uint8 RGB (red fastest) for a WebGL 3D texture (live video preview)."""
    g = np.linspace(0, 1, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(g, g, g, indexing="ij")
    grid = np.stack([rr, gg, bb], -1).reshape(size * size, size, 3)
    return (np.clip(grade(grid, r, log_lut), 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    img = rng.random((64, 64, 3), dtype=np.float32)
    assert np.allclose(grade(img, {}), img, atol=2e-4), "default recipe must be identity"
    assert sanitize({"contrast": 9, "bogus": 1, "temp": "x", "strength": float("nan")}) == {**DEFAULT, "contrast": 1.0}
    warm = grade(img, {"temp": 0.8})
    assert warm[..., 0].mean() > img[..., 0].mean() and warm[..., 2].mean() < img[..., 2].mean()
    lift = grade(np.zeros((2, 2, 3), np.float32), {"blacks": 1})
    assert 0.1 < lift.mean() < 0.14, lift.mean()
    assert grade(img, {"exposure": 1}).mean() > img.mean()
    # monotonic grey ramp under a heavy recipe
    ramp = np.repeat(np.linspace(0, 1, 256, dtype=np.float32)[None, :, None], 3, 2)
    heavy = grade(ramp, {"contrast": 1, "shadows": -1, "highlights": 1, "rolloff": 1, "blacks": .5})[0, :, 1]
    assert (np.diff(heavy) > -1e-3).all(), "tone curve must stay monotone"
    # hue band: pushing red saturation only changes reddish pixels
    px = np.array([[[0.8, 0.2, 0.2], [0.2, 0.7, 0.2]]], np.float32)
    o = grade(px, {"red_sat": 1})
    assert abs(o[0, 1] - px[0, 1]).max() < 0.02 and (o[0, 0].max() - o[0, 0].min()) > 0.6 - 0.02
    # LUT bake matches direct grading (identity-sampled grid, trilinear)
    rec = {"contrast": .4, "temp": .3, "saturation": .2, "shadow_amt": .5, "shadow_hue": 220, "blacks": .3}
    cube = to_cube(rec, 33).splitlines()[2:]
    lut = np.array([[float(v) for v in ln.split()] for ln in cube], np.float32).reshape(33, 33, 33, 3)  # b,g,r
    pts = rng.random((500, 3), dtype=np.float32)
    f = pts * 32
    i0 = np.minimum(f.astype(int), 31)
    t = f - i0
    acc = 0
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                wgt = (t[:, 0] if dr else 1 - t[:, 0]) * (t[:, 1] if dg else 1 - t[:, 1]) * (t[:, 2] if db else 1 - t[:, 2])
                acc = acc + wgt[:, None] * lut[i0[:, 2] + db, i0[:, 1] + dg, i0[:, 0] + dr]
    err = np.abs(acc - grade(pts[None], rec)[0]).mean()
    assert err < 0.01, err
    assert len(to_lut_bytes({}, 17)) == 17 ** 3 * 3
    # Samsung Log: white-paper reference points, and exposure before the conversion keeps highlight detail
    for lin_v, code in ((0, 0.125124), (0.01, 0.206562), (0.18, 0.527859), (0.9, 0.708700), (12.0, 1.0)):
        assert abs(float(slog_encode(lin_v)) - code) < 1e-4 and abs(float(slog_decode(code)) - lin_v) < 2e-3 * max(lin_v, 1)
    g17 = np.linspace(0, 1, 17, dtype=np.float32)
    fake = np.clip(np.stack(np.meshgrid(g17, g17, g17, indexing="ij")[::-1], -1) * 1.5, 0, 1)  # a LUT that clips above 0.667
    hi = np.array([[[0.72] * 3, [0.80] * 3]], np.float32)
    assert np.allclose(apply_cube(hi, fake), 1) and np.diff(grade(hi, {"exposure": -2}, fake)[0, :, 0])[0] > 0.05
    assert np.allclose(grade(hi, {}, fake), apply_cube(hi, fake))
    print(f"ok: identity, sanitiser, wb, blacks, monotone, hue band, LUT mean err {err:.4f}")
