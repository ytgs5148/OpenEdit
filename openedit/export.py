"""Photo export tuned to give Instagram as little reason as possible to re-compress.

Specs (third-party 2026 guides + Instagram Help Centre; unverified by upload): width 1080, aspect between 3:4 and
1.91:1, sRGB JPEG ~90 %, plus the app's "Upload at highest quality" toggle. We minimise re-compression; we cannot prevent it.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageFilter

from . import fx, matte as mt
from .decode import decode
from .recipe import finish, sanitize

# name: (width, height or None, description). None height = keep aspect, clamped to 3:4 .. 1.91:1
PRESETS = {
    "ig_feed": (1080, None, "Feed, keeps your framing (cropped only if outside 3:4 .. 1.91:1)"),
    "ig_3x4": (1080, 1440, "Feed tall 3:4, centre crop"),
    "ig_4x5": (1080, 1350, "Feed portrait 4:5, centre crop"),
    "ig_square": (1080, 1080, "Feed square, centre crop"),
    "ig_story": (1080, 1920, "Story / Reel cover 9:16, centre crop"),
    "full": (None, None, "Full resolution, JPEG quality 95"),
}
SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def target_size(w, h, preset):
    """(crop box fractions, out size) for source size w x h."""
    tw, th, _ = PRESETS[preset]
    if tw is None:
        return (0, 0, w, h), (w, h)
    if th is None:
        asp = min(max(w / h, 0.75), 1.91)
        th = round(tw / asp)
    want = tw / th
    cw, ch = (round(h * want), h) if w / h > want else (w, round(w / want))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return (x0, y0, x0 + cw, y0 + ch), (tw, th)


def _resize_float(x, size):
    """Lanczos on float32 channels (keeps gradients smooth; no 8-bit rounding before grain/dither)."""
    return np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(x[..., c]), "F").resize(size, Image.Resampling.LANCZOS))
                     for c in range(3)], -1)


def export_photo(path, recipe, out, preset="ig_feed", seed=0):
    """Decode (supersampled), grade, resize to the preset, add vignette/grain at final scale, write sRGB JPEG."""
    tw, th, _ = PRESETS[preset]
    recipe = sanitize(recipe)
    keep = min(recipe.get("crop", (0, 0, 1, 1))[2:])  # a tighter crop needs more source pixels
    x = decode(path, None if tw is None else int(2 * max(tw, th or tw) / keep))
    m = mt.matte(x) if fx.needs_matte(recipe) and mt.available() else None
    x = fx.apply(x, recipe, m)  # grade, masks, effects, straighten, crop
    box, size = target_size(x.shape[1], x.shape[0], preset)
    x = x[box[1]:box[3], box[0]:box[2]]
    if size != (x.shape[1], x.shape[0]):
        x = _resize_float(x, size)
    x = finish(np.clip(x, 0, 1), recipe, seed=seed)
    # tiny dither so smooth skies do not band after 8-bit + JPEG
    x = x + np.random.default_rng(seed).uniform(-0.5, 0.5, x.shape).astype(np.float32) / 255
    im = Image.fromarray((np.clip(x, 0, 1) * 255 + .5).astype("u1"))
    if tw is not None:  # light output sharpening after the downscale
        im = im.filter(ImageFilter.UnsharpMask(radius=0.8, percent=40, threshold=2))
    out = Path(out)
    im.save(out, quality=95 if tw is None else 90, optimize=True, subsampling=0, icc_profile=SRGB)
    return out


def check_photo(path, preset="ig_feed"):
    """[(label, ok, detail)] against the Instagram photo spec we export to."""
    im = Image.open(path)
    w, h = im.size
    kb = Path(path).stat().st_size // 1024
    return [("JPEG", im.format == "JPEG", im.format), ("width 1080 (or smaller original)", w <= 1080, f"{w}px"),
            ("aspect 9:16" if preset == "ig_story" else "aspect 3:4 .. 1.91:1",
             abs(w / h - 9 / 16) < .005 if preset == "ig_story" else 0.75 - 0.005 <= w / h <= 1.91 + 0.005, f"{w / h:.2f}"),
            ("sRGB profile embedded", bool(im.info.get("icc_profile")), ""), ("file under 8 MB", kb < 8192, f"{kb} KB")]


if __name__ == "__main__":
    assert target_size(4000, 3000, "ig_feed") == ((0, 0, 4000, 3000), (1080, 810)) or target_size(4000, 3000, "ig_feed")[1] == (1080, 810)
    assert target_size(3000, 4000, "ig_feed") == ((0, 0, 3000, 4000), (1080, 1440))  # 3:4 phone portrait stays whole
    box, size = target_size(2000, 4000, "ig_feed")  # taller than 3:4 -> cropped to it
    assert size == (1080, 1440) and box == (0, 666, 2000, 3333), (box, size)
    assert target_size(6000, 1000, "ig_feed")[1] == (1080, 565)  # panorama clamped to 1.91:1
    assert target_size(4000, 3000, "ig_story")[1] == (1080, 1920)
    root = Path(__file__).resolve().parent.parent / "samples/downloads"
    import tempfile
    f = root / "canon90D.CR3"
    if f.exists():
        o = Path(tempfile.gettempdir()) / "openedit_export.jpg"
        export_photo(f, {"contrast": .3, "grain": .3}, o, "ig_4x5")
        im = Image.open(o)
        assert im.size == (1080, 1350) and im.info.get("icc_profile"), im.size
        assert all(ok for _, ok, _ in check_photo(o)), check_photo(o)
        export_photo(f, {}, o, "ig_story")
        assert all(ok for _, ok, _ in check_photo(o, "ig_story")), check_photo(o, "ig_story")
        print(f"ok: sizes, export {o} {o.stat().st_size // 1024} KB")
    else:
        print("ok: sizes (no sample for the file test)")
