"""Local web app: python3 -m openedit.server [file] [--host 0.0.0.0] [--port 8765]

Stdlib only. Binds 127.0.0.1 by default and requires a random token (printed URL). With --host 0.0.0.0 (e.g. to use
the UI from the phone browser) the token is the only protection, so keep it on a trusted network.
"""
import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from . import ai, decode, export, fx, looks, matte, recipe, update as updater, video

HERE = Path(__file__).resolve().parent
OUT_DIR = Path.home() / "Pictures" / "OpenEdit"
UPLOADS = Path.home() / ".cache" / "openedit" / "uploads"
PREVIEW = 1600
MY_LOOKS = Path.home() / ".config" / "openedit" / "looks.json"


def my_looks():
    try:
        return {k: recipe.sanitize(v) for k, v in json.loads(MY_LOOKS.read_text()).items()}
    except (OSError, ValueError):
        return {}
SESS, JOBS = {}, {}
NVENC = False  # set at start: is h264_nvenc usable (checked with a 1-frame test encode)
LOCK = threading.Lock()
CUT_LOCK = threading.Lock()


def jpeg(arr_u8, q=86):
    import io
    b = io.BytesIO()
    Image.fromarray(arr_u8).save(b, "JPEG", quality=q)
    return b.getvalue()


def new_job(fn):
    """Run fn(job) in a thread. job = {status, progress, steps, result, error}; fn updates it."""
    jid = uuid.uuid4().hex[:8]
    job = {"status": "running", "progress": 0.0, "steps": [], "result": None, "error": None}
    JOBS[jid] = job

    def go():
        try:
            job["result"] = fn(job)
            job["status"] = "done"
        except Exception as e:  # surfaced to the UI, never swallowed silently
            job["error"] = str(e) or e.__class__.__name__
            job["status"] = "error"
            traceback.print_exc()
    threading.Thread(target=go, daemon=True).start()
    return jid


def open_file(path):
    p = Path(path).expanduser()
    if not p.is_file():
        raise ValueError(f"no such file: {p}")
    ext = p.suffix.lower()
    sid = uuid.uuid4().hex[:8]
    if ext in video.VIDEO_EXT:
        info = video.probe(p)
        warn = None
        if info["kind"] == "log" and not video.find_log_lut():
            warn = ("Looks like Samsung Log but the Samsung LUT was not found; put 'Samsung Log to Rec709 3DLUT_v1.0.cube' "
                    "in samples/samsung_luts/, luts/ or ~/Downloads and reopen the clip.")
        frames = video.frames(p, info, 3, PREVIEW)
        lut = video.log_cube(info["kind"])  # not None: frames are Samsung Log and every render goes through grade(log_lut=)
        prev = frames[1] if lut is None else recipe.grade(frames[1], {}, lut)
        s = {"id": sid, "path": p, "type": "video", "info": info, "frames": frames, "prev": prev, "kind": info["kind"], "warn": warn,
             "log_lut": lut}
    elif ext in decode.PHOTO_EXT:
        prev = decode.decode(p, PREVIEW)
        s = {"id": sid, "path": p, "type": "photo", "prev": prev, "frames": [prev], "warn": None}
    else:
        raise ValueError(f"unsupported file type {ext}")
    s["stats"] = looks.stats(s["prev"])
    with LOCK:
        SESS[sid] = s
    if s["type"] == "video" and not shutil.which("omalauncher"):  # phone: only when the user asks to play (it pegs the CPU)
        start_proxy(s)
    return s


PROXIES = Path.home() / ".cache" / "openedit" / "proxy"


def start_proxy(s):
    """Build the playable preview clip in the background; the UI polls /api/proxy_status."""
    s["proxy"] = {"state": "building", "path": None, "error": None}
    PROXIES.mkdir(parents=True, exist_ok=True)
    for old in PROXIES.glob("*"):
        if time.time() - old.stat().st_mtime > 2 * 86400:
            old.unlink(missing_ok=True)

    def go():
        try:
            s["proxy"]["path"] = video.make_proxy(s["path"], s["info"], PROXIES / f"{s['id']}.mp4", s["kind"])
            s["proxy"]["state"] = "ready"
        except Exception as e:
            s["proxy"].update(state="error", error=str(e))
    threading.Thread(target=go, daemon=True).start()


def cutout(s, i):
    """Subject matte of preview frame i (cached), or None when the model is not installed."""
    if not matte.available():
        return None
    got = s.setdefault("mattes", {})
    with CUT_LOCK:  # the preview asks twice at once (fast + full); compute the cut-out only once
        if i not in got:
            f = s["frames"][i]
            got[i] = matte.matte(f if s.get("log_lut") is None else recipe.grade(f, {}, s["log_lut"]))
    return got[i]


def render_frame(s, i, r, small=False):
    """Preview of frame i with the whole recipe -> uint8."""
    r = recipe.sanitize(r)
    x, m = s["frames"][i], cutout(s, i) if fx.needs_matte(r) else None
    if small:  # half size while a slider is moving
        x = decode.shrink(x, PREVIEW // 2)
        if m is not None:
            m = np.asarray(Image.fromarray(m.astype(np.float32), "F").resize((x.shape[1], x.shape[0])), np.float32)
    return (recipe.finish(fx.apply(x, r, m, s.get("log_lut")), r) * 255 + .5).astype("u1")


def portable(r):
    """A grade that can move to another picture: drop the parts tied to this one's composition."""
    r = recipe.sanitize(r)
    r.pop("crop", None)
    r.pop("masks", None)
    r["angle"] = 0
    return r


def ai_view(s):
    """What Claude sees: the ungraded image, how to render a recipe over it, and the subject cut-out."""
    if s["type"] == "photo":
        return s["prev"], {"cutout": cutout(s, 0)}
    lut = s.get("log_lut")
    x = video.contact([f if lut is None else recipe.grade(f, {}, lut) for f in s["frames"]])
    mats = [cutout(s, i) for i in range(len(s["frames"]))]

    def render(r):
        return video.contact([recipe.finish(fx.apply(f, r, mats[i], lut), r) for i, f in enumerate(s["frames"])])
    note = ("\nThis is video: the image shows 3 frames of one clip side by side. Mask and crop coordinates are fractions of ONE "
            "frame, and stay fixed while the camera and subject move, so keep radial/linear masks soft and crops generous.")
    if lut is not None:
        note += ai.LOG_NOTE
    cut = None if mats[0] is None else video.contact([np.repeat(m[..., None], 3, 2) for m in mats])[..., 0]
    return x, {"render": render, "note": note, "cutout": cut}


def session_info(s):
    d = {"id": s["id"], "name": s["path"].name, "type": s["type"], "warn": s["warn"], "frames": len(s["frames"]),
         "stats": s["stats"], "w": s["prev"].shape[1], "h": s["prev"].shape[0]}
    if s["type"] == "video":
        i = s["info"]
        d.update(kind=s["kind"], dur=round(i["dur"], 1), fps=round(i["fps"], 1), src=f"{i['w']}x{i['h']}")
    return d


class H(BaseHTTPRequestHandler):
    server_version = "OpenEdit"

    def log_message(self, *a):
        pass

    # ---- plumbing
    def send(self, code, body=b"", ctype="application/json", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser cancelled the request (e.g. a slider moved on); nothing to do

    def send_file_range(self, path, ctype):
        """Serve a file with HTTP Range support (browsers need it to seek in <video>)."""
        size = path.stat().st_size
        a, b = 0, size - 1
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m:
            if m.group(1):
                a = int(m.group(1))
                b = min(int(m.group(2)), size - 1) if m.group(2) else min(a + (8 << 20) - 1, size - 1)
            elif m.group(2):
                a = max(size - int(m.group(2)), 0)
        if a > b or a >= size:
            return self.send(416, {"error": "bad range"}, extra={"Content-Range": f"bytes */{size}"})
        self.send_response(206 if m else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        if m:
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(a)
                left = b - a + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def authed(self):
        srv = self.server
        host = self.headers.get("Host", "")
        if srv.strict_host and host not in (f"127.0.0.1:{srv.port}", f"localhost:{srv.port}"):
            return False  # DNS-rebinding guard
        q = parse_qs(urlparse(self.path).query)
        tok = self.headers.get("X-Token") or (q.get("t") or [""])[0]
        return secrets.compare_digest(tok, srv.token)

    def body_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def session(self, sid):
        s = SESS.get(sid)
        if not s:
            raise KeyError("unknown or expired image, reopen it")
        return s

    # ---- routes
    def do_GET(self):
        try:
            if self.path.split("?")[0] in ("/icon.png", "/favicon.png"):  # public, harmless, the browser fetches it without the token
                return self.send(200, (HERE / "assets" / self.path.split("?")[0][1:]).read_bytes(), "image/png")
            if not self.authed():
                return self.send(403, {"error": "bad token"})
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/":
                return self.send(200, (HERE / "ui.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/meta":
                return self.send(200, {"keys": {k: list(v) for k, v in recipe.R.items()}, "bands": recipe.BANDS,
                                       "looks": {n: looks.look(n) for n in looks.LOOKS}, "my_looks": my_looks(),
                                       "photo_presets": {k: v[2] for k, v in export.PRESETS.items()},
                                       "video_presets": {k: v[2] for k, v in video.PRESETS.items()},
                                       "out_dir": str(OUT_DIR), "claude": bool(shutil.which("claude")),
                                       "matte": matte.available(), "phone_pick": bool(shutil.which("omalauncher")), "nvenc": NVENC, "version": updater.version(), "initial": getattr(self.server, "initial", None)})
            if u.path == "/api/update_check":
                try:
                    return self.send(200, updater.check())
                except Exception as e:  # offline, rate limited, or a private repo (404)
                    return self.send(200, {"error": str(e), "current": updater.version(), "update": False})
            if u.path == "/api/proxy_status":
                p = self.session(q.get("id", "")).get("proxy") or {"state": "none", "error": None}
                return self.send(200, {"state": p["state"], "error": p["error"]})
            if u.path == "/api/matte_png":
                f = PROXIES / f"{self.session(q.get('id', ''))['id']}_matte.png"
                if not f.is_file():
                    return self.send(404, {"error": "not ready"})
                return self.send(200, f.read_bytes(), "image/png")
            if u.path == "/api/proxy_file":
                p = self.session(q.get("id", "")).get("proxy") or {}
                if p.get("state") != "ready":
                    return self.send(404, {"error": "preview clip not ready"})
                return self.send_file_range(Path(p["path"]), "video/mp4")
            if u.path == "/api/job":
                j = JOBS.get(q.get("id", ""))
                return self.send(200 if j else 404, j or {"error": "no such job"})
            if u.path == "/api/download":
                f = (OUT_DIR / Path(q.get("f", "")).name)
                if not f.is_file():
                    return self.send(404, {"error": "not found"})
                ct = "video/mp4" if f.suffix == ".mp4" else "image/jpeg"
                return self.send(200, f.read_bytes(), ct, {"Content-Disposition": f'attachment; filename="{f.name}"'})
            if u.path == "/api/cube":
                s = self.session(q.get("id", ""))
                r = json.loads(q.get("r", "{}"))
                return self.send(200, recipe.to_cube(r, 33, s.get("log_lut")).encode(), "text/plain",
                                 {"Content-Disposition": f'attachment; filename="{s["path"].stem}.cube"'})
            return self.send(404, {"error": "not found"})
        except Exception as e:
            self.send(400, {"error": str(e)})

    def do_POST(self):
        try:
            if not self.authed():
                return self.send(403, {"error": "bad token"})
            path = urlparse(self.path).path
            if path == "/api/upload":  # raw body, name in X-Name
                name = re.sub(r"[^\w.\- ]", "_", Path(self.headers.get("X-Name", "upload")).name)[:120]
                UPLOADS.mkdir(parents=True, exist_ok=True)
                for old in UPLOADS.glob("*"):  # batches need every upload to stay until exported; drop only stale ones
                    if time.time() - old.stat().st_mtime > 2 * 86400:
                        old.unlink(missing_ok=True)
                dest = UPLOADS / f"{uuid.uuid4().hex[:6]}_{name}"
                left = int(self.headers.get("Content-Length") or 0)
                with open(dest, "wb") as f:
                    while left > 0:
                        chunk = self.rfile.read(min(1 << 20, left))
                        if not chunk:
                            break
                        f.write(chunk)
                        left -= len(chunk)
                s = open_file(dest)
                s["orig_name"] = name
                return self.send(200, session_info(s) | {"name": name})
            if path == "/api/phone_pick":  # Omalauncher: Android's own picker (gallery, Files...); the picks land in ~/Downloads
                dl = Path.home() / "Downloads"
                dl.mkdir(exist_ok=True)
                t0 = time.time() - 1
                try:
                    subprocess.run(["omalauncher", "pick"], capture_output=True, timeout=600, stdin=subprocess.DEVNULL)
                except FileNotFoundError:
                    raise ValueError("`omalauncher` command not found (only available inside Omalauncher's Linux)") from None
                new = sorted(f for f in dl.iterdir() if f.is_file() and f.stat().st_mtime >= t0)
                return self.send(200, {"files": [session_info(open_file(f)) | {"name": f.name} for f in new]})
            b = self.body_json()
            if path == "/api/phone_save":  # phone: copy to /sdcard/DCIM/OpenEdit (the gallery sees it) and open Android's share sheet
                f = OUT_DIR / Path(b.get("f", "")).name
                if not f.is_file():
                    raise ValueError("file not found")
                saved = None
                pics = Path("/sdcard/DCIM/OpenEdit")  # photos and videos; the gallery lists it as its own album
                try:
                    pics.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, pics / f.name)
                    saved = str(pics / f.name)
                except OSError:
                    pass
                try:
                    subprocess.run(["omalauncher", "share", str(f)], capture_output=True, timeout=30, stdin=subprocess.DEVNULL)
                except (FileNotFoundError, subprocess.TimeoutExpired):
                    pass
                return self.send(200, {"saved": saved})
            if path == "/api/open":
                return self.send(200, session_info(open_file(b["path"])))
            if path == "/api/looks":  # save / delete a personal look
                name = re.sub(r"[^\w .&+-]", "", str(b.get("name", "")))[:40].strip()
                if not name:
                    raise ValueError("give the look a name")
                cur = my_looks()
                if b.get("delete"):
                    cur.pop(name, None)
                else:
                    cur[name] = portable(b.get("recipe", {}))
                MY_LOOKS.parent.mkdir(parents=True, exist_ok=True)
                MY_LOOKS.write_text(json.dumps(cur, indent=1))
                return self.send(200, {"my_looks": cur})
            s = self.session(b.get("id"))
            if path == "/api/render":  # live preview; "original": true = ungraded, but framed like the grade
                i = min(max(int(b.get("frame", 1 if s["type"] == "video" else 0)), 0), len(s["frames"]) - 1)
                r = recipe.sanitize(b.get("recipe", {}))
                if b.get("original"):  # for Log video the "original" is the plain conversion
                    r = {k: r[k] for k in ("angle", "crop") if k in r}
                return self.send(200, jpeg(render_frame(s, i, r, bool(b.get("fast")))), "image/jpeg")
            if path == "/api/update_apply":
                return self.send(200, {"version": updater.apply(updater.check())})
            if path == "/api/proxy_start":
                s = self.session(b.get("id", ""))
                if s["type"] == "video" and (s.get("proxy") or {}).get("state") not in ("building", "ready"):
                    start_proxy(s)
                return self.send(200, {})
            if path == "/api/lut":  # live video preview: recipe -> 33^3 uint8 LUT ("plain": a mask's adjustment, never via Log)
                lut = None if b.get("plain") else s.get("log_lut")
                return self.send(200, recipe.to_lut_bytes(b.get("recipe", {}), 33, lut), "application/octet-stream")
            if path == "/api/matte_atlas":  # subject cut-out of the whole clip for the live preview
                if s["type"] != "video" or not matte.available():
                    raise ValueError("subject cut-out is not available")
                PROXIES.mkdir(parents=True, exist_ok=True)

                def work(job):
                    return video.matte_atlas(s["path"], s["info"], s["kind"], PROXIES / f"{s['id']}_matte.png",
                                             progress=lambda p: job.__setitem__("progress", p))
                return self.send(200, {"job": new_job(work)})
            if path == "/api/auto":
                return self.send(200, {"recipe": looks.auto_grade(s["prev"])})
            if path == "/api/ai":
                goal, rounds = str(b.get("goal", ""))[:800], max(1, min(int(b.get("rounds", ai.ROUNDS)), 12))
                base = portable(b["base"]) if b.get("base") else None
                x, kw = ai_view(s)
                if b.get("ref"):  # "copy this look": another uploaded picture
                    kw["ref"] = self.session(b["ref"])["prev"]

                def work(job):
                    res = ai.refine_loop(x, goal, rounds, on_step=lambda st: job["steps"].append(
                        {"notes": st["notes"], "recipe": st["recipe"]}), base=base, **kw)
                    s["ai"] = {"sid": res["session"], "dir": res["dir"]}
                    return {"recipe": res["recipe"], "cost": round(res["cost"], 3)}
                return self.send(200, {"job": new_job(work)})
            if path == "/api/feedback":  # "make it warmer" etc.
                text = str(b.get("text", "")).strip()
                if not text:
                    raise ValueError("say what to change")
                x, kw = ai_view(s)

                def work(job):
                    st = s.get("ai") or {}
                    wd = st.get("dir") or tempfile.mkdtemp(prefix="openedit_ai_")
                    r, notes, cost, sid = ai.feedback(x, recipe.sanitize(b.get("recipe", {})), text, wd, st.get("sid"), **kw)
                    s["ai"] = {"sid": sid, "dir": wd}
                    job["steps"].append({"notes": notes, "recipe": r})
                    return {"recipe": r, "notes": notes, "cost": round(cost, 3)}
                return self.send(200, {"job": new_job(work)})
            if path == "/api/export":
                r, preset = b.get("recipe", {}), b.get("preset")
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                stem = s["path"].stem
                if s["type"] == "photo":
                    if preset not in export.PRESETS:
                        raise ValueError("unknown photo preset")
                    out = OUT_DIR / f"{stem}_{preset}.jpg"

                    def work(job):
                        export.export_photo(s["path"], r, out, preset)
                        job["progress"] = 1.0
                        return {"file": out.name, "kb": out.stat().st_size // 1024,
                                "checks": export.check_photo(out, preset) if preset != "full" else []}
                else:
                    if preset not in video.PRESETS:
                        raise ValueError("unknown video preset")
                    out = OUT_DIR / f"{stem}_{preset}.mp4"

                    def work(job):
                        video.export(s["path"], r, out, preset, hw=bool(b.get("hw")), fps_out=60 if b.get("fps") == 60 else 30,
                                     progress=lambda p: job.__setitem__("progress", p))
                        return {"file": out.name, "kb": out.stat().st_size // 1024, "checks": video.check(out, preset)}
                return self.send(200, {"job": new_job(work)})
            return self.send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc()
            self.send(400, {"error": str(e)})


def saved_token(rotate=False):
    """The URL token is kept in ~/.config/openedit/token (mode 600) so bookmarks / home-screen shortcuts keep working."""
    f = Path.home() / ".config" / "openedit" / "token"
    if rotate or not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(secrets.token_urlsafe(16))
    return f.read_text().strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--update", action="store_true", help="download and install the latest GitHub release, then exit")
    ap.add_argument("--new-token", action="store_true", help="rotate the saved access token")
    a = ap.parse_args()
    if a.update:
        info = updater.check()
        print(f"installed {info['current']}, latest {info['latest']}")
        if info["update"]:
            print("updated to", updater.apply(info), "- restart OpenEdit")
        return
    global NVENC
    NVENC = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=256x256:d=0.1", "-c:v", "h264_nvenc",
                            "-f", "null", "-"], capture_output=True).returncode == 0
    srv = ThreadingHTTPServer((a.host, a.port), H)
    srv.token, srv.port, srv.strict_host = saved_token(a.new_token), a.port, a.host in ("127.0.0.1", "localhost")
    url = f"http://{'127.0.0.1' if srv.strict_host else a.host}:{a.port}/?t={srv.token}"
    if a.file:
        srv.initial = session_info(open_file(a.file))
    print("OpenEdit:", url)
    if a.no_browser:
        print("\nServer is running (this window must stay open). Copy the link above into your phone's browser.\n"
              "Tip: bookmark it or 'Add to Home screen' - the token stays the same. Ctrl+C here to stop.")
    if not shutil.which("claude"):
        print("warning: `claude` CLI not found; AI grading disabled")
    if not a.no_browser:
        threading.Thread(target=lambda: (time.sleep(0.5), __import__("webbrowser").open(url)), daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
