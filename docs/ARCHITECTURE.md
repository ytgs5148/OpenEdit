# How OpenEdit is put together

Python standard library HTTP server + one HTML page. numpy, Pillow, ffmpeg and LibRaw do the pixel work; the logged-in
`claude` CLI does the judging. No API key, no torch.

## The recipe
A grade is a small dict of clamped numbers (`openedit/recipe.py`): exposure, white balance, tone curve, hue bands, split
toning, grain, vignette, and optionally `crop` and up to four `masks`. Claude returns a recipe, never pixels, so detail
and skin stay intact. Everything pointwise bakes into a 3D `.cube` LUT, which is how one grade reaches stills, the WebGL
video preview and the ffmpeg export identically.

## Modules
| file | job |
|---|---|
| `decode.py` | JPEG/PNG/TIFF, RAW (LibRaw), Expert RAW (JPEG XL DNG via `djxl`), HEIC (libheif) |
| `recipe.py` | recipe keys, sanitiser, `grade()`, LUT baking, Samsung Log curves |
| `fx.py` | spatial work: masks, clarity, sharpen, glow, halation, background blur, straighten, crop |
| `matte.py` | optional subject cut-out (onnxruntime + rembg models) |
| `looks.py` | starter looks and the deterministic auto-grade |
| `ai.py` | the `claude -p` loop: propose, critique the render next to the original, refine |
| `export.py` / `video.py` | Instagram-friendly photo and video export with spec checklists |
| `server.py` + `ui.html` | token-protected API and the responsive UI; WebGL2 shader for live video grading |
| `update.py` | self-update from GitHub Releases (sha256-checked, atomic swap) |

## Ideas worth knowing
- **Order of operations** is fixed: global grade, masked adjustments, background blur, clarity, sharpen, glow, halation,
  straighten, crop. Photos (numpy), video export (ffmpeg filter graph) and the live preview (GLSL) implement the same order;
  `tests/video_parity.py` compares every effect between the video export and the photo pipeline.
- **Samsung Log**: exposure and white balance act on the Log footage *before* Samsung's Rec.709 LUT, to keep highlight detail.
- **Colour labels**: exports are re-labelled BT.709 explicitly (`setparams`); otherwise Log/HDR sources leave BT.2020 tags
  on Rec.709 pixels and phones display wrong colours.
- **GLSL**: `pow()` of a negative number is undefined and gives NaN on some phone GPUs; the shader squares instead.
- **Claude only sees small previews**; it is shown the cut-out and may decline it when it is wrong.

## Tests
Self-checks live in each module (`python3 -m openedit.<module>`). `tests/` drives the real UI in headless Chromium and needs
`chromium` and the `websockets` package (development only).
