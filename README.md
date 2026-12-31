# OpenEdit

AI colour grading for photos and video, using the **logged-in `claude` CLI** (no API key). Built for Galaxy S24 files
(DNG, Expert RAW, Samsung Log video), Canon RAW and plain JPEG, with Instagram-friendly export. Linux only; one responsive web
UI for desktop and phone.

**[Watch the 25 s demo](https://github.com/ytgs5148/OpenEdit/releases/download/v1.0.0/openedit-demo.mp4)** (sample photos are Creative Commons, credited in the video).

    ./openedit.sh                 # opens the app in your browser (token in the URL)
    ./openedit.sh photo.dng       # start with a file loaded
    ./openedit.sh --doctor        # check dependencies
    ./openedit.sh --cutout        # optional: subject cut-out (onnxruntime + about 222 MB of models)

Needs: python3 + numpy + Pillow, ffmpeg, LibRaw (`dcraw_emu`), libjxl (`djxl`), and `claude` logged in.
Arch: `sudo pacman -S python-numpy python-pillow ffmpeg libraw libjxl libheif`.

## What it does
- **Claude tab (main path).** Optional style goal, then *Grade with Claude*: Claude sees the image, proposes a recipe, then
  critiques its own render next to the original and refines it (up to 8 passes, at least 4 before it may call it done).
  Default model `claude-opus-5-5`; set `OPENEDIT_MODEL` to change. Quality over speed and cost.
  - **Movie style** (27 film looks) and **Copy a look…** (grade towards any picture you give it).
  - **Tell Claude what to change**: "warmer, brighter face"; it continues the same session.
  - **My looks**, **batch** grading and export, and every pass kept as a version.
- **Masks and composition.** Radial, gradient, subject and background masks, crop and straighten, clarity, dehaze, sharpen,
  glow, halation and background blur, for photos and video. Subject masks use the optional cut-out. On video, shaped masks and
  the crop stay fixed while the picture moves; only the subject cut-out follows.
- **Video.** Claude grades from three frames; the recipe becomes a LUT for the whole clip and plays live in the page (WebGL).
  Samsung Log gets exposure and white balance before Samsung's Rec.709 conversion. Export checks itself against the spec below.
- **Looks / Auto / Adjust.** 12 starter looks, a highlight-aware auto-grade (the no-AI baseline), and a slider for every key.

## Export
Files go to `~/Pictures/OpenEdit/` (on the phone, the Save button copies them to `DCIM/OpenEdit`).
- Photo: sRGB JPEG, 1080 wide, between 3:4 and 1.91:1 (also 4:5, square, 9:16, or full size), quality 90.
- Video: H.264 MP4, 1080 wide, 30 or 60 fps, AAC 48 kHz, at most 12 Mbps, faststart, labelled Rec.709.

The Instagram numbers come from public guides and Instagram's help pages, not from test uploads; Instagram re-compresses
whatever you send, so also switch on *Upload at highest quality* in its app. Record in 4K if you like: Instagram plays 1080p.

## Formats
- S24 DNG and **Expert RAW (JPEG XL DNG)**, Canon CR2/CR3, JPEG/PNG/TIFF, HEIC/HEIF.
- **Samsung Log** is detected and converted with Samsung's official LUT, which you must download yourself (it needs a Samsung
  login): *Samsung Log to Rec709 3DLUT_v1.0.cube* from developer.samsung.com/mobile/samsung-log-video.html, into `luts/` or
  `~/Downloads`. HDR10/HLG clips are tone-mapped to SDR (tested only on synthetic HDR). Plain SDR works.

## Subject cut-out (optional)
`./openedit.sh --cutout` installs `onnxruntime` and two [rembg](https://github.com/danielgatis/rembg) models (checksums
verified): `isnet-general-use` (better, used when present) and `silueta` (small, about 3x faster; `--small` installs only it).
On video the cut-out runs 6 times a second, so export is slow: minutes for a 5 second clip on a laptop, longer on a phone.

## Phone (Galaxy S24 + Omalauncher / Arch)
Download `openedit-vX.Y.Z.tar.gz` from Releases, extract it, run `./install-phone.sh` inside the Arch terminal, log in once
with `claude`, then start OpenEdit from the launcher; it opens in Android's browser (GPU and hardware video decode).
The launcher updates itself from the latest release on each start and installs the cut-out models on first run.
To use the UI from another device: `./openedit.sh --host 0.0.0.0`; the URL token is the only protection, so use a trusted network.
Forks: set `OPENEDIT_REPO=owner/name` for the updater, and put a read-only token in `~/.config/openedit/gh_token` if the repo is private.

Maintainers: bump `openedit/VERSION`, run `./make-bundle.sh --release`, attach `dist/openedit-vX.Y.Z.tar.gz` and its `.sha256` to a release.

## Checks
    python3 -m openedit.decode; python3 -m openedit.recipe; python3 -m openedit.looks; python3 -m openedit.fx
    python3 -m openedit.matte; python3 -m openedit.ai; python3 -m openedit.export; python3 -m openedit.video [clip]
    python3 tests/video_parity.py <clip>   # every effect: video export vs the photo pipeline
    python3 tests/ui_check.py <url>        # drives the UI in headless Chromium (dev only; needs chromium + websockets)

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how it fits together.

## Notes
OpenEdit is an independent project. It is not affiliated with or endorsed by Samsung, Instagram/Meta or Anthropic; those names
are used only to say what it works with. Colour constants for Samsung Log come from Samsung's public white paper. The cut-out
models are third-party (rembg, MIT) and are downloaded, not bundled. Using `claude` is subject to Anthropic's terms and your plan's limits.

## Licence
MIT, see [LICENSE](LICENSE).
