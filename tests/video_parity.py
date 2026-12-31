"""Every effect, one at a time: does the exported video look like the photo pipeline / preview? python3 tests/video_parity.py <clip>"""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from openedit import fx, recipe, video

clip = sys.argv[1]
info = video.probe(clip)
lut = video.log_cube(info["kind"])
CASES = {"plain": {}, "exposure": {"exposure": 0.6}, "dehaze": {"dehaze": 0.8}, "vignette": {"vignette": 0.6}, "grain": {"grain": 0.3},
         "radial": {"masks": [{"type": "radial", "x": .4, "y": .5, "rx": .3, "ry": .2, "exposure": -1.5}]},
         "radial_inv": {"masks": [{"type": "radial", "invert": True, "exposure": -1.2}]},
         "linear": {"masks": [{"type": "linear", "x": .5, "y": 0, "x2": .5, "y2": .6, "exposure": -1, "temp": -.6}]},
         "clarity": {"clarity": 0.8}, "soften": {"clarity": -0.8}, "sharpen": {"sharpen": 0.8}, "glow": {"glow": 0.8},
         "halation": {"halation": 0.8}, "crop": {"crop": [.1, .15, .7, .7]}, "angle": {"angle": 6},
         "subject": {"masks": [{"type": "subject", "exposure": 0.8}]}, "background": {"masks": [{"type": "background", "exposure": -1}]},
         "bg_blur": {"bg_blur": 0.8}}
bad = []
with tempfile.TemporaryDirectory() as d:
    src = Path(d) / "short.mp4"  # one second is enough
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-t", "1", "-c", "copy", str(src)], check=True)
    sinfo = video.probe(src)
    frame = video.frames(src, sinfo, 1, 1920, kind=info["kind"], workdir=d)[0]
    for name, r in ((n, CASES[n]) for n in (sys.argv[2:] or CASES)):
        out = video.export(src, r, Path(d) / f"{name}.mp4", "keep", kind=info["kind"])
        png = Path(d) / f"{name}.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{sinfo['dur'] / 2:.2f}", "-i", str(out), "-frames:v", "1", str(png)], check=True)
        got = np.asarray(Image.open(png).convert("RGB"), np.float32)
        m = None
        if fx.needs_matte(r):
            from openedit import matte
            m = matte.matte(frame if lut is None else recipe.grade(frame, {}, lut))
        ref = recipe.finish(fx.apply(frame, r, m, lut), {**r, "grain": 0})
        ref = Image.fromarray((ref * 255 + .5).astype("u1"))
        w, h = got.shape[1], got.shape[0]
        k = max(w / ref.width, h / ref.height)
        ref = ref.resize((round(ref.width * k), round(ref.height * k)), Image.Resampling.LANCZOS)
        ref = np.asarray(ref.crop(((ref.width - w) // 2, (ref.height - h) // 2, (ref.width - w) // 2 + w, (ref.height - h) // 2 + h)), np.float32)
        diff, shift = float(np.abs(got - ref).mean()), float(got.mean() - ref.mean())
        ok = diff < (8 if name == "grain" else 6) and abs(shift) < 3
        bad += [] if ok else [name]
        print(f"{'ok ' if ok else 'BAD'} {name:12s} mean diff {diff:5.1f}  brightness shift {shift:+5.1f}   (0..255)", flush=True)
print("all effects match" if not bad else f"mismatch: {bad}")
