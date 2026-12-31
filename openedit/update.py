"""Self-update from GitHub Releases. The release asset is openedit-<tag>.tar.gz (+ .sha256) holding an `openedit-app/` tree.
Only the code is replaced (openedit/, *.sh, README); your luts/, looks and settings are never touched."""
import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

REPO = os.environ.get("OPENEDIT_REPO", "ytgs5148/OpenEdit")  # forks: set OPENEDIT_REPO=owner/name
ROOT = Path(__file__).resolve().parent.parent
KEEP = ("openedit", "openedit.sh", "install-phone.sh", "README.md", "LICENSE")  # what an update may replace


def version():
    return (ROOT / "openedit" / "VERSION").read_text().strip()


def _vt(v):
    return tuple(int(n) for n in re.findall(r"\d+", v)[:3])


def _token():
    """Optional read-only GitHub token (only needed for a private fork): ~/.config/openedit/gh_token"""
    f = Path.home() / ".config" / "openedit" / "gh_token"
    return f.read_text().strip() if f.exists() else ""


class _NoAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # asset downloads redirect to a pre-signed host: drop the token
        r = super().redirect_request(req, fp, code, msg, headers, newurl)
        if r:
            r.remove_header("Authorization")
        return r


def _get(url, timeout=20, accept="application/vnd.github+json"):
    h = {"User-Agent": "openedit-updater", "Accept": accept}
    if _token() and url.startswith("https://api.github.com/"):
        h["Authorization"] = "Bearer " + _token()
    return urllib.request.build_opener(_NoAuthOnRedirect).open(urllib.request.Request(url, headers=h), timeout=timeout)


def check():
    """-> {current, latest, update: bool, notes, asset, sha_asset}. Raises on network/API errors (private repo = 404)."""
    rel = json.load(_get(f"https://api.github.com/repos/{REPO}/releases/latest"))
    assets = {a["name"]: a["url"] for a in rel.get("assets", [])}  # API url: works for public and (with a token) private repos
    tgz = next((n for n in assets if n.endswith(".tar.gz")), None)
    cur, new = version(), rel["tag_name"].lstrip("v")
    return {"current": cur, "latest": new, "update": bool(tgz) and _vt(new) > _vt(cur), "notes": (rel.get("body") or "")[:600],
            "asset": assets.get(tgz), "sha_asset": assets.get(tgz + ".sha256") if tgz else None}


def apply(info):
    """Download, verify sha256, extract safely, swap the code in. Returns the new version. Restart the app afterwards."""
    if not info.get("asset") or not info.get("sha_asset"):
        raise RuntimeError("release has no tarball + .sha256 asset")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        data = _get(info["asset"], 120, "application/octet-stream").read()
        want = _get(info["sha_asset"], 20, "application/octet-stream").read().split()[0].decode()
        if hashlib.sha256(data).hexdigest() != want:
            raise RuntimeError("download failed its sha256 check; nothing was changed")
        (td / "a.tgz").write_bytes(data)
        with tarfile.open(td / "a.tgz") as t:
            for m in t.getmembers():  # no absolute paths, no .., no links, only the known tree
                p = Path(m.name)
                if p.is_absolute() or ".." in p.parts or not (m.isfile() or m.isdir()) or p.parts[0] != "openedit-app":
                    raise RuntimeError(f"unsafe path in release: {m.name}")
            t.extractall(td / "x", filter="data")
        src = td / "x" / "openedit-app"
        if not (src / "openedit" / "VERSION").exists():
            raise RuntimeError("release is missing openedit/VERSION")
        for name in KEEP:
            s, d = src / name, ROOT / name
            if not s.exists():
                continue
            new, old = ROOT / (name + ".new"), ROOT / (name + ".old")  # copy first, then rename: a killed update keeps a working app
            shutil.rmtree(new, ignore_errors=True)
            shutil.rmtree(old, ignore_errors=True)
            if s.is_dir():
                shutil.copytree(s, new)
                if d.exists():
                    d.rename(old)
                new.rename(d)
                shutil.rmtree(old, ignore_errors=True)
            else:
                shutil.copy2(s, new)
                new.replace(d)
    return version()


if __name__ == "__main__":
    import sys
    assert _vt("0.10.0") > _vt("0.9.9") and _vt("v1.0") == (1, 0)
    if "--check" in sys.argv:
        print(check())
    else:
        print("ok: version", version())
