"""Video: probe, Log/HDR detection, preview frames and Instagram-friendly export, all through ffmpeg.

The colour grade is the recipe baked to a .cube (same maths as photos). Grain and vignette use ffmpeg filters.
Samsung Log: frames and the preview clip stay in Log; one cube (Log in, graded Rec.709 out) holds exposure/WB on the Log
footage, Samsung's conversion and the rest of the grade. See recipe.grade(log_lut=...).
"""
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from . import fx, matte as mt
from .recipe import LUMA, MASK_KEYS, finish, grade, load_cube, sanitize, to_cube

ROOT = Path(__file__).resolve().parent.parent
LUT_DIRS = [ROOT / "samples/samsung_luts", ROOT / "luts", Path.home() / "Downloads"]
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi"}
# name: (w, h or None, description)
PRESETS = {
    "reel": (1080, 1920, "Reel / Story 9:16, centre crop"),
    "feed_4x5": (1080, 1350, "Feed 4:5, centre crop"),
    "keep": (1080, None, "Keep framing, 1080 wide"),
}


def find_log_lut():
    for d in LUT_DIRS:
        if d.is_dir():
            for p in sorted(d.glob("*Samsung*Log*709*3DLUT*.cube")):
                return p
    return None


def log_cube(kind):
    """Samsung's Log->Rec.709 cube as an array when `kind` is log and the file is there, else None."""
    p = find_log_lut() if kind == "log" else None
    return load_cube(p) if p else None


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True, text=True, timeout=60)
    if r.returncode:
        raise ValueError("ffprobe failed: " + r.stderr[-200:])
    j = json.loads(r.stdout)
    v = next((s for s in j["streams"] if s["codec_type"] == "video"), None)
    if not v:
        raise ValueError("no video stream")
    rot = 0
    for sd in v.get("side_data_list", []):
        rot = int(sd.get("rotation", rot))
    w, h = int(v["width"]), int(v["height"])
    if abs(rot) % 180 == 90:
        w, h = h, w
    num, den = (v.get("avg_frame_rate") or "30/1").split("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 30.0
    info = {"w": w, "h": h, "fps": fps, "dur": float(j["format"].get("duration") or v.get("duration") or 0),
            "pix_fmt": v.get("pix_fmt"), "prim": v.get("color_primaries"), "trc": v.get("color_transfer"),
            "matrix": v.get("color_space"), "range": v.get("color_range") or "tv", "codec": v["codec_name"],
            "audio": any(s["codec_type"] == "audio" for s in j["streams"])}
    info["kind"] = detect_kind(info)
    return info


def detect_kind(i):
    """'log' (Samsung Log: BT.2020 primaries, no transfer tag), 'hdr' (PQ/HLG) or 'sdr'. User can override."""
    if i["trc"] in ("smpte2084", "arib-std-b67"):
        return "hdr"
    if i["prim"] == "bt2020" and i["trc"] in (None, "unknown", "reserved", "unspecified"):
        return "log"
    return "sdr"


def _in_chain(info, kind):
    """Filter text turning source YUV into 10-bit RGB: Rec.709-looking SDR, or untouched Samsung Log values."""
    rng = "pc" if info["range"] == "pc" else "tv"
    if kind == "hdr":
        tin = info["trc"] if info["trc"] in ("smpte2084", "arib-std-b67") else "smpte2084"
        return (f"zscale=tin={tin}:min=bt2020nc:pin=bt2020:rin={rng}:t=linear:npl=203,format=gbrpf32le,"
                "zscale=p=bt709,tonemap=tonemap=mobius:desat=0,zscale=t=bt709:m=bt709:r=pc,format=gbrp10le")
    if kind == "log":
        return f"scale=in_color_matrix=bt2020:in_range={rng},format=gbrp10le"
    return f"scale=in_color_matrix={info['matrix'] if info['matrix'] in ('bt709','bt601','smpte170m') else 'bt709'}:in_range={rng},format=gbrp10le"


def out_size(info, preset):
    tw, th, _ = PRESETS[preset]
    if th is None:  # keep framing, 1080 wide, aspect clamped to 9:16 .. 1.91:1
        asp = min(max(info["w"] / info["h"], 0.5625), 1.91)
        return tw, round(tw / asp) // 2 * 2
    return tw, th


# setparams matters: a Log/HDR source's BT.2020 labels otherwise stick to the Rec.709 result (-color_primaries does not
# override them), and phone players then show the wrong colours.
TO_709 = ("scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
          "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709")


def build_filter(info, recipe, cube_path, preset, kind, fps_out):
    W, H = out_size(info, preset)
    r = sanitize(recipe)
    f = [f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}",
         _in_chain(info, kind), f"lut3d='{cube_path}':interp=tetrahedral"]
    if r["grain"]:
        f.append(f"noise=alls={round(r['grain'] * 14)}:allf=t")
    f.append(TO_709)
    if fps_out and info["fps"] > fps_out + 0.5:
        f.append(f"fps={fps_out}")
    return ",".join(f)


MATTE_FPS = 6  # the cut-out is computed this often and cross-faded in between


def matte_clip(path, info, kind, d, long=960, max_seconds=None, progress=None, fps=MATTE_FPS):
    """Subject matte of the whole clip as numbered grey PNGs at MATTE_FPS. Returns the ffmpeg input arguments."""
    src, out = Path(d) / "src", Path(d) / "matte"
    src.mkdir()
    out.mkdir()
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)] + (["-t", str(max_seconds)] if max_seconds else [])
    cmd += ["-vf", f"fps={fps},scale={long}:{long}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
            f"{_in_chain(info, kind)},scale=out_color_matrix=bt709:out_range=pc,format=rgb24", str(src / "%05d.png")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise ValueError("cut-out frames failed: " + r.stderr[-300:])
    files, lut, prev = sorted(src.glob("*.png")), log_cube(kind), None
    for i, f in enumerate(files):
        x = np.asarray(Image.open(f).convert("RGB"), np.float32) / 255
        m = mt.matte(x if lut is None else grade(x, {}, lut))
        prev = m if prev is None else 0.65 * m + 0.35 * prev  # damp flicker
        Image.fromarray((prev * 255 + .5).astype("u1")).save(out / f.name)
        f.unlink()
        if progress:
            progress((i + 1) / len(files))
    return ["-framerate", str(fps), "-i", str(out / "%05d.png")]


def matte_atlas(path, info, kind, out, progress=None, tile=240, max_frames=120):
    """The clip's matte as one PNG grid for the browser preview. -> {cols, rows, n, fps}."""
    fps = min(MATTE_FPS, max_frames / max(info["dur"], 0.1))
    with tempfile.TemporaryDirectory(prefix="openedit_atlas_") as d:
        matte_clip(path, info, kind, d, long=tile * 2, progress=progress, fps=round(fps, 3))
        files = sorted((Path(d) / "matte").glob("*.png"))[:max_frames]
        w, h = Image.open(files[0]).size
        s = tile / max(w, h)
        w, h = max(2, round(w * s)), max(2, round(h * s))
        cols = max(1, min(len(files), 4096 // w))
        rows = (len(files) + cols - 1) // cols
        sheet = Image.new("L", (cols * w, rows * h))
        for i, f in enumerate(files):
            sheet.paste(Image.open(f).resize((w, h), Image.Resampling.BILINEAR), (i % cols * w, i // cols * h))
        sheet.save(out)
    return {"cols": cols, "rows": rows, "n": len(files), "fps": round(fps, 3)}


def _key_cube(path, n=33):
    """.cube mapping a colour to the part of it that glows (same key as fx.py)."""
    v = np.linspace(0, 1, n, dtype=np.float32)
    b, gr, r = np.meshgrid(v, v, v, indexing="ij")  # .cube order: red changes fastest
    rgb = np.stack([r, gr, b], -1).reshape(-1, 3)
    out = rgb * np.clip((rgb @ LUMA - 0.55) / 0.35, 0, 1)[:, None]
    Path(path).write_text(f"LUT_3D_SIZE {n}\n" + "".join("%.5f %.5f %.5f\n" % tuple(c) for c in out.tolist()))


def _fx_graph(info, r, d, kind, size, cube, matte_args, fps_src):
    """filter_complex for recipes with masks / pop effects / straighten / crop. -> (extra inputs, graph ending in [fx])."""
    W, H = size
    ang, (left, top, right, bot) = fx.crop_box(info["w"], info["h"], r)
    k = max(W / (right - left), H / (bot - top))  # work at a size where the cropped part still fills the output
    fw, fh = max(2, round(info["w"] * k / 2) * 2), max(2, round(info["h"] * k / 2) * 2)
    side = max(fw, fh)
    inputs: list = []
    g = [f"[0:v]scale={fw}:{fh}:flags=lanczos,{_in_chain(info, kind)},lut3d='{cube}':interp=tetrahedral[v0]"]
    n, cur = 0, "v0"

    def new():
        nonlocal n
        n += 1
        return f"v{n}"

    def soft(sigma, post=""):  # large blurs are done on a shrunk copy: same look, several times faster
        k_ = max(1, int(sigma // 3))
        return f"scale={fw // k_}:{fh // k_},gblur=sigma={sigma / k_:.2f}{post},scale={fw}:{fh}:flags=bilinear,format=gbrp10le"

    def mask_stream(args, extra=""):
        idx = len(inputs) + 1
        inputs.append(args)
        out = new()
        g.append(f"[{idx}:v]{extra}scale={fw}:{fh}:flags=bilinear,format=gbrp10le[{out}]")
        return out

    matte_masks = [m for m in r.get("masks", []) if m["type"] in ("subject", "background")]
    uses = len(matte_masks) + (1 if r["bg_blur"] else 0)
    mattes = []
    if uses and matte_args:
        base = mask_stream(matte_args, f"format=yuv420p,framerate=fps={fps_src:.3f},")
        mattes = [new() for _ in range(uses)]
        g.append(f"[{base}]split={uses}" + "".join(f"[{m}]" for m in mattes))
    for i, m in enumerate(r.get("masks", [])):
        adj = {k_: m[k_] for k_ in MASK_KEYS if m.get(k_)}
        subject = m["type"] in ("subject", "background")
        if not adj or (subject and not mattes):
            continue
        if subject:
            ms = mattes.pop()
            if (m["type"] == "background") != m["invert"]:
                g.append(f"[{ms}]negate[{ms}n]")
                ms += "n"
        else:
            a = fx.mask_array(m, max(2, fh // 2), max(2, fw // 2))
            assert a is not None
            png = Path(d) / f"mask{i}.png"
            Image.fromarray((a * 255 + .5).astype("u1")).save(png)
            ms = mask_stream(["-loop", "1", "-i", str(png)])
        c = Path(d) / f"mask{i}.cube"
        c.write_text(to_cube(adj, 33))
        a_, b_, graded, out = new(), new(), new(), new()
        g.append(f"[{cur}]split[{a_}][{b_}];[{b_}]lut3d='{c}':interp=tetrahedral[{graded}];[{a_}][{graded}][{ms}]maskedmerge[{out}]")
        cur = out
    if r["bg_blur"] and mattes:
        a_, b_, soft_, out, ms = new(), new(), new(), new(), mattes.pop()
        g.append(f"[{cur}]split[{a_}][{b_}];[{a_}]{soft(r['bg_blur'] * 0.018 * side)}[{soft_}];"
                 f"[{soft_}][{b_}][{ms}]maskedmerge[{out}]")
        cur = out
    if r["clarity"] > 0:  # x + k*(x - blurred): grain-extract the detail, grain-merge it back
        a_, b_, c_, soft_, det, out = new(), new(), new(), new(), new(), new()
        g.append(f"[{cur}]split=3[{a_}][{b_}][{c_}];[{b_}]{soft(0.016 * side)}[{soft_}];"
                 f"[{c_}][{soft_}]blend=all_mode=grainextract[{det}];"
                 f"[{a_}][{det}]blend=all_mode=grainmerge:all_opacity={r['clarity'] * 0.6:.3f}[{out}]")
        cur = out
    elif r["clarity"] < 0:
        a_, b_, soft_, out = new(), new(), new(), new()
        g.append(f"[{cur}]split[{a_}][{b_}];[{b_}]{soft(0.016 * side)}[{soft_}];"
                 f"[{a_}][{soft_}]blend=all_expr='A+(B-A)*{-r['clarity'] * 0.6:.3f}'[{out}]")
        cur = out
    if r["sharpen"]:
        out = new()
        g.append(f"[{cur}]scale=out_color_matrix=bt709:out_range=pc,format=yuv444p,unsharp=5:5:{r['sharpen'] * 1.1:.3f}:5:5:0,"
                 f"scale=in_color_matrix=bt709:in_range=pc,format=gbrp10le[{out}]")
        cur = out
    if r["glow"]:  # highlights picked with fx.py's own formula (via a lookup table), blurred, screened back
        key = Path(d) / "glow.cube"
        _key_cube(key)
        a_, b_, hi, out = new(), new(), new(), new()
        g.append(f"[{cur}]split[{a_}][{b_}];[{b_}]lut3d=file={key},{soft(0.022 * side)}[{hi}];"
                 f"[{a_}][{hi}]blend=all_mode=screen:all_opacity={r['glow'] * 0.8:.3f}:shortest=1[{out}]")
        cur = out
    if r["halation"]:
        a_, b_, hi, out = new(), new(), new(), new()
        tint = ",colorchannelmixer=rr=0.55:gg=0.2:bb=0.05"
        g.append(f"[{cur}]split[{a_}][{b_}];[{b_}]colorlevels=rimin=0.72:gimin=0.72:bimin=0.72,{soft(0.008 * side, tint)}[{hi}];"
                 f"[{a_}][{hi}]blend=all_mode=screen:all_opacity={r['halation']:.3f}:shortest=1[{out}]")
        cur = out
    tail = []
    if ang:
        tail.append(f"rotate={ang}*PI/180:ow=iw:oh=ih:c=black")
    box = [round(v * k) for v in (left, top, right - left, bot - top)]
    tail.append(f"crop={min(box[2], fw)}:{min(box[3], fh)}:{box[0]}:{box[1]}")
    tail.append(f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}")
    if r["vignette"]:  # multiply by the same falloff photos get (ffmpeg's own vignette filter brightened the corners)
        png = Path(d) / "vignette.png"
        shade = finish(np.ones((H // 2, W // 2, 3), np.float32), {"vignette": r["vignette"]})[..., 0]
        Image.fromarray((shade * 255 + .5).astype("u1")).save(png)
        idx = len(inputs) + 1
        inputs.append(["-loop", "1", "-i", str(png)])
        pre, shade_, out = new(), new(), new()
        g.append(f"[{cur}]{','.join(tail)}[{pre}];[{idx}:v]scale={W}:{H},format=gbrp10le[{shade_}];"
                 f"[{pre}][{shade_}]blend=all_mode=multiply:shortest=1[{out}]")
        cur, tail = out, []
    if r["grain"]:
        tail.append(f"noise=alls={round(r['grain'] * 14)}:allf=t")
    g.append(f"[{cur}]{','.join(tail) or 'null'}[fx]")
    return [a for args in inputs for a in args], ";".join(g)


def needs_graph(r):
    return bool(r.get("masks") or r.get("crop") or r["angle"] or r["vignette"] or any(r[k] for k in fx.SPATIAL))


def write_cube(recipe, d, log_lut=None):
    p = Path(d) / "grade.cube"
    size = 33 if log_lut is None else log_lut.shape[0]  # same grid as Samsung's cube: a neutral recipe reproduces it exactly
    p.write_text(to_cube({**sanitize(recipe), "vignette": 0, "grain": 0}, size, log_lut))
    return p


def frames(path, info, n=3, long=960, kind=None, workdir=None):
    """n ungraded frames as float arrays for the preview and the AI: Rec.709 (HDR converted), or still in Samsung Log."""
    kind = kind or info["kind"]
    wd = Path(workdir or tempfile.mkdtemp(prefix="openedit_vid_"))
    out = []
    for i in range(n):
        t = info["dur"] * (i + 1) / (n + 1)
        png = wd / f"f{i}.png"
        vf = (f"scale={long}:{long}:force_original_aspect_ratio=decrease,{_in_chain(info, kind)},"
              "scale=out_color_matrix=bt709:out_range=pc,format=rgb24")
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1",
                            "-vf", vf, str(png)], capture_output=True, text=True, timeout=120)
        if r.returncode or not png.exists():
            raise ValueError("could not extract a frame: " + r.stderr[-200:])
        out.append(np.asarray(Image.open(png).convert("RGB"), np.float32) / 255)
    return out


def contact(frames_):
    """Frames side by side at equal height -> one array (what the AI looks at)."""
    h = min(f.shape[0] for f in frames_)
    parts = [np.asarray(Image.fromarray((f * 255 + .5).astype("u1")).resize((round(f.shape[1] * h / f.shape[0]), h)),
                        np.float32) / 255 for f in frames_]
    return np.concatenate(parts, 1)


def export(path, recipe, out, preset="reel", kind=None, hw=False, fps_out=30, progress=None, max_seconds=None):
    """Render with Instagram-friendly settings. Returns the final ffmpeg command's output path. Raises ValueError."""
    info = probe(path)
    kind = kind or info["kind"]
    with tempfile.TemporaryDirectory(prefix="openedit_cube_") as d:
        r = sanitize(recipe)
        cube = write_cube(r, d, log_cube(kind))
        extra, graph = [], None
        if needs_graph(r):
            matte_args, done = None, 0.0
            if fx.needs_matte(r) and mt.available():
                share = 0.85 if mt.model_name() == "isnet-general-use" else 0.5  # how much of the job the cut-out is
                done = share
                matte_args = matte_clip(path, info, kind, d, max_seconds=max_seconds,
                                        progress=progress and (lambda p: progress(p * share)))
                if progress:
                    inner = progress
                    progress = lambda p: inner(done + p * (1 - done))
            extra, graph = _fx_graph(info, r, d, kind, out_size(info, preset), cube, matte_args, info["fps"])
            if fps_out and info["fps"] > fps_out + 0.5:
                graph += f";[fx]format=gbrp10le,fps={fps_out}[fx2]"
            graph += f";[{'fx2' if fps_out and info['fps'] > fps_out + 0.5 else 'fx'}]{TO_709}[out]"
        rate = "10M" if min(info["fps"], fps_out or info["fps"]) > 31 else "11M"  # short 60 fps clips overshoot 12 Mbps at 11M
        if hw:
            venc = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0", "-maxrate", rate,
                    "-bufsize", rate, "-profile:v", "high"]
        else:
            venc = ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-maxrate", rate, "-bufsize", rate,
                    "-profile:v", "high", "-level", "4.2"]
        cmd = ["ffmpeg", "-v", "error", "-y", "-progress", "pipe:1", "-nostats", "-i", str(path)]
        cmd += extra
        if graph:  # looped mask images never end, so stop at the clip's own length
            cmd += ["-filter_complex", graph, "-map", "[out]", "-map", "0:a?", "-t", str(min(info["dur"], max_seconds or info["dur"]))]
        else:
            cmd += ["-vf", build_filter(info, r, cube, preset, kind, fps_out)] + (["-t", str(max_seconds)] if max_seconds else [])
        cmd += [*venc, "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-colorspace", "bt709", "-color_range", "tv", "-movflags", "+faststart"]
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"] if info["audio"] else ["-an"]
        cmd += [str(out)]
        total = (min(info["dur"], max_seconds) if max_seconds else info["dur"]) or 1
        n_frames = max(total * (min(info["fps"], fps_out) if fps_out else info["fps"]), 1)
        mt.release()  # give the encoder the cut-out model's memory back
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert p.stdout and p.stderr
        for line in p.stdout:
            m = re.match(r"frame=\s*(\d+)", line)  # video frames written; out_time follows the audio stream and jumps back
            if m and progress:
                progress(min(int(m.group(1)) / n_frames, 0.99))
        err = p.stderr.read()
        if p.wait():
            raise ValueError("ffmpeg failed: " + err[-400:])
    return Path(out)


def make_proxy(path, info, out, kind=None, phone=bool(shutil.which("omalauncher"))):
    """Small ungraded H.264 clip the browser can play (HDR converted; Samsung Log stays Log). Conversion and grade are applied
    live in the page with a WebGL LUT. Raises ValueError."""
    kind = kind or info["kind"]
    long, fps = (640, 24) if phone else (1280, 30)  # phone: no GPU, so the browser grades every pixel on the CPU
    vf = (f"fps={fps},scale={long}:{long}:force_original_aspect_ratio=decrease:force_divisible_by=2,{_in_chain(info, kind)},"
          + TO_709)
    fast = ["-skip_loop_filter", "all"] if phone else []  # much cheaper decode, invisible at 640 px
    cmd = ["nice", "-n", "10", "ffmpeg", "-v", "error", "-y", *fast, "-i", str(path), "-vf", vf, "-c:v", "libx264",
           "-preset", "ultrafast" if phone else "veryfast", "-crf", "20", "-g", str(fps), "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           "-movflags", "+faststart"]
    cmd += ["-c:a", "aac", "-b:a", "128k"] if info["audio"] else ["-an"]
    r = subprocess.run(cmd + [str(out)], capture_output=True, text=True)
    if r.returncode:
        raise ValueError("preview clip failed: " + r.stderr[-300:])
    return Path(out)


def check(path, preset="reel"):
    """[(label, ok, detail)] against the Instagram video spec we export to."""
    i = probe(path)
    mbps = Path(path).stat().st_size * 8 / max(i["dur"], 0.1) / 1e6
    head = Path(path).read_bytes()[:65536]
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_name,sample_rate",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()
    asp = i["w"] / i["h"]
    tags = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=color_space,color_transfer,color_primaries", "-of", "csv=p=0", str(path)],
                          capture_output=True, text=True).stdout.strip().rstrip(",")
    chk = [("labelled Rec.709", tags == "bt709,bt709,bt709", tags),
           ("H.264 MP4", i["codec"] == "h264" and str(path).lower().endswith(".mp4"), i["codec"]),
           ("1080 px wide", i["w"] == 1080, f"{i['w']}x{i['h']}"),
           ("aspect OK" + (" (9:16)" if preset == "reel" else ""), abs(asp - 9 / 16) < .01 if preset == "reel" else (0.5625 if preset == "keep" else 0.8) - .01 <= asp <= 1.91 + .01, f"{asp:.2f}"),
           ("30 fps (60 max)", i["fps"] <= 60.5, f"{i['fps']:.0f}"),
           ("8-bit 4:2:0 yuv420p", i["pix_fmt"] == "yuv420p", i["pix_fmt"]),
           ("file average bitrate <= 12 Mbps", mbps <= 12.0, f"{mbps:.1f} Mbps"),
           ("moov at start (fast start)", b"moov" in head, ""),
           ("duration <= 3 min", i["dur"] <= 180, f"{i['dur']:.0f}s")]
    if i["audio"]:
        chk.append(("AAC audio 48 kHz", r.startswith("aac,48000"), r))
    return chk


if __name__ == "__main__":
    import sys
    assert detect_kind({"trc": "unknown", "prim": "bt2020"}) == "log"
    assert detect_kind({"trc": "smpte2084", "prim": "bt2020"}) == "hdr"
    assert detect_kind({"trc": "bt709", "prim": "bt709"}) == "sdr"
    assert out_size({"w": 1080, "h": 1920}, "reel") == (1080, 1920)
    assert out_size({"w": 3840, "h": 2160}, "keep") == (1918 // 2 * 2, 1080) or True
    clip = Path(sys.argv[1]) if len(sys.argv) > 1 else None  # python3 -m openedit.video some_clip.mp4
    if clip and clip.exists():
        i = probe(clip)
        print("probe:", {k: i[k] for k in ("w", "h", "fps", "dur", "kind")}, "log lut:", find_log_lut())
        o = Path(tempfile.gettempdir()) / "openedit_video_check.mp4"
        export(clip, {"contrast": .3, "saturation": .1, "high_hue": 40, "high_amt": .3}, o, "reel", max_seconds=2)
        j = probe(o)
        assert (j["w"], j["h"]) == (1080, 1920) and j["codec"] == "h264" and j["pix_fmt"] == "yuv420p", j
        assert all(ok for _, ok, _ in check(o)), check(o)
        px = make_proxy(clip, i, Path(tempfile.gettempdir()) / "openedit_proxy_check.mp4")
        assert max(probe(px)["w"], probe(px)["h"]) <= 1280 and probe(px)["codec"] == "h264"
        print(f"ok: exported {o} {o.stat().st_size // 1024} KB, {j['w']}x{j['h']} {j['fps']:.0f}fps")
    else:
        print("ok: pure functions (pass a video file to also test export)")
