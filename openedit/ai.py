"""AI grading through the logged-in `claude` CLI (no API key). Claude only ever returns recipe numbers.

Flags per Claude Code docs: never --bare (it ignores the subscription login); --safe-mode keeps the user's own
CLAUDE.md/hooks out of the grading session; image is shown through the Read tool.
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .fx import apply
from .recipe import R, MASK_KEYS, finish, json_schema, sanitize
from .looks import stats

MODEL = os.environ.get("OPENEDIT_MODEL", "claude-opus-5-5")  # strongest model the plan includes; quality over cost/time
PREVIEW = 1600
ROUNDS = 8
MIN_PASSES = 4  # Claude may not declare the grade finished before this many passes (when that many are allowed)


class ClaudeError(RuntimeError):
    pass


def run_claude(prompt, schema, cwd, session=None, timeout=300):
    """One `claude -p` call -> (structured dict, session_id, usd). Raises ClaudeError."""
    cmd = ["claude", "-p", prompt, "--safe-mode", "--strict-mcp-config", "--tools", "Read", "--allowedTools", "Read",
           "--output-format", "json", "--json-schema", json.dumps(schema)]
    if MODEL:
        cmd += ["--model", MODEL]
    if session:
        cmd += ["--resume", session]
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        raise ClaudeError("`claude` CLI not found in PATH") from None
    except subprocess.TimeoutExpired:
        raise ClaudeError(f"claude timed out after {timeout}s") from None
    return parse_output(p.stdout, p.stderr, p.returncode)


def parse_output(stdout, stderr="", code=0):
    try:
        res = json.loads(stdout)
    except json.JSONDecodeError:
        raise ClaudeError(f"claude gave no JSON (exit {code}): {(stderr or stdout)[:300]}") from None
    if res.get("is_error"):
        raise ClaudeError(str(res.get("result") or res.get("subtype"))[:300])
    out = res.get("structured_output")
    if out is None:
        try:
            out = json.loads(res.get("result") or "")
        except json.JSONDecodeError:
            raise ClaudeError("claude reply did not match the schema: " + str(res.get("result"))[:200]) from None
    return out, res.get("session_id"), float(res.get("total_cost_usd") or 0)


# ---------------------------------------------------------------- prompts
KEYS = "\n".join(f"- {k} [{v[0]}..{v[1]}, neutral {v[2]}]: {v[3]}" for k, v in R.items())

BRIEF = f"""You are a senior colourist grading ONE image for Instagram (cinematic, polished, natural skin, no crushed
blacks or clipped highlights unless it is the intended look). You do not edit pixels: you return a JSON recipe that a
renderer applies on top of the neutral decode. Every key is optional; omit a key to leave it neutral.
Quality is all that matters: take your time, inspect highlights, shadows, skin and colour casts carefully. Prefer confident moves over many tiny ones.
Lessons from blind tests on the author's taste (edit freely): they prefer images that are bright enough and punchy (clean contrast, rich
but believable colour) over dull or muted ones, and they rejected grades that added too much light to night/dusk scenes.
So: the main subject (face, skin, hero object) must be properly exposed, not left dim; keep highlight clipping under ~3%;
do not mute colours unless the goal asks for it, and read words like "soft", "moody" or "film" as a style applied on top of
a healthy, well-exposed image, never as permission to leave it flat, grey or underexposed. Night and dusk scenes should
stay dark where the light is dark; do not lift them toward daylight. Keep the subject recognisable and colours believable.

Make the picture POP, like a skilled retoucher: don't stop at a global colour grade. Direct the eye to the subject with
local masks, fix the composition with crop/angle, and use effects where they serve the image. Taste matters: every move
must still look like a great photograph, not a filter; no halos, no plastic skin, no glow that washes the picture out.
But be BOLD enough to matter: before and after must look obviously different even at phone-thumbnail size. When the goal asks
for the subject to stand out or be isolated, do it decisively: surroundings roughly 0.6 to 1.2 stops darker and less
saturated (more for bright, busy backgrounds), subject brighter and crisper, bg_blur if the cut-out is right. Timid 0.2-stop
masks are a failure. If the cut-out wrongly includes an object, still isolate with an inverted radial around the real subject.

"masks" (up to 4), each = a region plus its own adjustments ({", ".join(MASK_KEYS)}):
- radial: centre x,y and radii rx,ry; feather 0..1; invert=true affects everything OUTSIDE (a custom vignette).
- linear: full effect at (x,y) fading to nothing at (x2,y2), e.g. darken a sky from the top.
- subject / background: the exact cut-out of the main subject (or everything else), only when a cut-out is provided.
Coordinates are fractions 0..1 of the ORIGINAL uncropped frame (x from left, y from top).
"crop" [left, top, width, height]: only when it clearly improves composition (distractions at the edges, weak framing,
subject placement). Never cut heads, hands or the subject; keep at least 60% of the frame; Instagram favours 4:5.
"angle": only for a visibly tilted horizon or verticals.

Recipe keys:
{KEYS}

Order of operations: exposure/temp/tint in linear light, then tone (rolloff, contrast, shadows, highlights, whites,
blacks), then saturation/vibrance, per-hue bands, split toning, then strength (blend with original), then masks, then
effects, then straighten and crop."""

SCHEMA = {"type": "object", "properties": {
    "recipe": json_schema(),
    "notes": {"type": "string", "description": "one or two sentences: what you did and why"},
    "done": {"type": "boolean", "description": "true if the grade needs no further changes"}},
    "required": ["recipe", "notes", "done"]}


def _save(x, path, long=PREVIEW):
    im = Image.fromarray((np.clip(x, 0, 1) * 255 + .5).astype("u1"))
    im.thumbnail((long, long), Image.Resampling.LANCZOS)
    im.save(path, quality=90)


def side_by_side(a, b, path):
    """Left original, right current render, saved as one JPEG (one image read keeps the call fast)."""
    h = min(a.shape[0], 700)
    def fit(x):
        im = Image.fromarray((np.clip(x, 0, 1) * 255 + .5).astype("u1"))
        return im.resize((round(im.width * h / im.height), h), Image.Resampling.LANCZOS)
    ia, ib = fit(a), fit(b)
    sheet = Image.new("RGB", (ia.width + ib.width + 8, h), (20, 20, 20))
    sheet.paste(ia, (0, 0))
    sheet.paste(ib, (ia.width + 8, 0))
    sheet.save(path, quality=90)


LOG_NOTE = ("\nThis is Samsung Log video: exposure, temp and tint are applied to the Log footage BEFORE its Rec.709 conversion, so "
            "lowering exposure really recovers highlight detail. Other keys act after the conversion.")


REF_NOTE = ("\nREFERENCE: read {path}. The user wants THAT look on their picture: match its palette, split of shadow vs highlight "
            "colour, contrast, black level, saturation and mood. Copy the grade only, never its content or framing.")
STYLE_WINS = ("\nWhen the goal names a film or gives a reference, matching that look wins over the general taste notes above: "
              "commit to it unmistakably (a dark film may be dark), while the subject stays readable.")


def propose(x, goal="", workdir=None, base=None, note="", cutout=None, ref=None):
    """One-shot: Claude sees the preview + stats, returns (recipe, notes, cost, session). `x` is a preview array."""
    wd = Path(workdir or tempfile.mkdtemp(prefix="openedit_ai_"))
    wd.mkdir(exist_ok=True, parents=True)
    _save(x, wd / "original.jpg")
    prompt = (f"{BRIEF}\n\nRead {wd / 'original.jpg'} (the neutral, ungraded image).\n"
              f"Measured stats (0..1 encoded luma): {json.dumps(stats(x))}\n"
              f"Goal from the user: {goal or 'make it cinematic and Instagram-worthy'}{note}{STYLE_WINS}")
    if ref is not None:
        _save(ref, wd / "reference.jpg", 1024)
        prompt += REF_NOTE.format(path=wd / "reference.jpg")
    if cutout is not None:
        w = np.clip(cutout, 0, 1)[..., None]
        _save(x * w + (1 - w) * np.array([0, 0.75, 0], np.float32), wd / "cutout.jpg")
        prompt += (f"\nAlso read {wd / 'cutout.jpg'}: green is what the cut-out model calls background. Use subject/background "
                   "masks and bg_blur only if it picked the right thing with clean edges; otherwise use radial/linear masks.")
    else:
        prompt += "\nNo subject cut-out is available: do not use subject/background masks or bg_blur."
    if base:
        prompt += f"\nStart from this recipe and refine it: {json.dumps(base)}"
    out, sid, cost = run_claude(prompt, SCHEMA, wd)
    return sanitize(out["recipe"]), out["notes"], cost, sid


def refine_loop(x, goal="", rounds=ROUNDS, workdir=None, on_step=None, base=None, render=None, note="", cutout=None, ref=None):
    """Render -> Claude critiques the render next to the original -> new recipe. Stops when Claude says done (after MIN_PASSES).
    Returns {"recipe", "history": [{recipe, notes, cost}], "cost"}. Rounds include the first proposal."""
    wd = Path(workdir or tempfile.mkdtemp(prefix="openedit_ai_"))
    render = render or (lambda r: finish(apply(x, r, cutout), r))  # x is the ungraded image Claude is shown
    recipe, notes, cost, sid = propose(x, goal, wd, base, note, cutout, ref)
    hist = [{"recipe": recipe, "notes": notes, "cost": cost}]
    total = cost
    if on_step:
        on_step(hist[-1])
    for i in range(1, rounds):
        cur = render(recipe)
        side_by_side(x, cur, wd / f"round{i}.jpg")
        prompt = (f"Read {wd / f'round{i}.jpg'}: LEFT is the original, RIGHT is your current render. Critique it honestly "
                  f"against the goal ({goal or 'cinematic, Instagram-worthy'}): look for clipped highlights, crushed or "
                  f"muddy shadows, colour casts, unnatural skin, over-saturation, visible mask edges or halos, a crop that cuts "
                  f"something important, effects that look fake; also ask whether the subject pops enough. Measured stats of the render: "
                  f"{json.dumps(stats(cur))}. Return the FULL improved recipe (not a diff). Be a demanding critic: name the "
                  f"weakest thing left and fix it. Set done=true only if you cannot name any further improvement."
                  + (f" Re-read {wd / 'reference.jpg'} and compare the RIGHT image with it side by side in your head: what still differs "
                     f"in colour, contrast and mood?" if ref is not None else "")
                  + (" This is the last pass and your result will not be rendered again, so make only small, safe corrections."
                     if i == rounds - 1 else ""))
        out, sid, cost = run_claude(prompt, SCHEMA, wd, session=sid)
        recipe = sanitize(out["recipe"])
        total += cost
        hist.append({"recipe": recipe, "notes": out["notes"], "cost": cost})
        if on_step:
            on_step(hist[-1])
        if out["done"] and i + 1 >= MIN_PASSES:
            break
    return {"recipe": recipe, "history": hist, "cost": total, "session": sid, "dir": str(wd)}


def feedback(x, recipe, text, workdir, session=None, render=None, note="", cutout=None):
    """The user asks for a change in words. Claude sees the current render next to the original and returns the full new
    recipe. Resumes the grading session when there is one (falls back to a fresh session if it expired)."""
    wd = Path(workdir)
    wd.mkdir(exist_ok=True, parents=True)
    cur = render(recipe) if render else finish(apply(x, recipe, cutout), recipe)
    img = wd / f"fb_{os.getpid()}_{abs(hash(text)) % 10**8}.jpg"
    side_by_side(x, cur, img)
    ask = (f"Read {img}: LEFT is the original, RIGHT is the current render. Current recipe: {json.dumps(recipe)}\n"
           f"Measured stats of the render: {json.dumps(stats(cur))}\n"
           f"The user asks: \"{text[:600]}\"\nApply exactly what they ask, keep everything else that already works, keep the image "
           f"well exposed and free of clipping, and return the FULL new recipe.")
    ask += note
    try:
        out, sid, cost = run_claude(ask if session else f"{BRIEF}\n\n{ask}", SCHEMA, wd, session=session)
    except ClaudeError:
        if not session:
            raise
        out, sid, cost = run_claude(f"{BRIEF}\n\n{ask}", SCHEMA, wd)  # session gone: start over with the brief
    return sanitize(out["recipe"]), out["notes"], cost, sid


if __name__ == "__main__":
    # offline checks of the parser; live use: python -m openedit.ai <photo> [goal]
    ok = json.dumps({"session_id": "s", "total_cost_usd": 0.01, "result": json.dumps({"recipe": {"contrast": 5}, "notes": "n", "done": True})})
    out, sid, c = parse_output(ok)
    assert sid == "s" and sanitize(out["recipe"])["contrast"] == 1.0
    out2, _, _ = parse_output(json.dumps({"structured_output": {"recipe": {}, "notes": "", "done": False}}))
    assert out2["done"] is False
    for bad in ("not json", json.dumps({"is_error": True, "result": "boom"}), json.dumps({"result": "plain text"})):
        try:
            parse_output(bad)
            raise SystemExit("should have raised")
        except ClaudeError:
            pass
    import sys
    if len(sys.argv) > 1:
        from .decode import decode
        res = refine_loop(decode(sys.argv[1], PREVIEW), " ".join(sys.argv[2:]), on_step=lambda s: print(s["notes"]))
        print(json.dumps(res["recipe"], indent=1), f"${res['cost']:.3f}")
    else:
        print("ok: output parser")
