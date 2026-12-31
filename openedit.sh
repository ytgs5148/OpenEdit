#!/usr/bin/env bash
# OpenEdit launcher. Usage: ./openedit.sh [photo-or-video] [--host 0.0.0.0] [--port N] [--no-browser]
#        ./openedit.sh --window     (phone) server + UI in a browser window
#        ./openedit.sh --cutout     install the optional subject cut-out (onnxruntime + 222 MB of models; --small: 44 MB, rougher)
#        ./openedit.sh --doctor     check dependencies
cd "$(dirname "$(readlink -f "$0")")" || exit 1
doctor() {
  local bad=0
  for c in python3 ffmpeg ffprobe dcraw_emu djxl claude; do
    if command -v "$c" >/dev/null; then printf '  ok       %s\n' "$c"; else printf '  MISSING  %s\n' "$c"; bad=1; fi
  done
  python3 -c "import numpy, PIL" 2>/dev/null && echo "  ok       python numpy + Pillow" || { echo "  MISSING  python numpy / Pillow"; bad=1; }
  command -v heif-dec >/dev/null || command -v heif-convert >/dev/null && echo "  ok       heif (HEIC photos)" || echo "  missing  libheif (only needed for .heic photos: pacman -S libheif)"
  local found=0
  for g in "samples/samsung_luts/*Samsung*Log*709*3DLUT*.cube" "luts/*Samsung*Log*709*3DLUT*.cube" "$HOME/Downloads/*Samsung*Log*709*3DLUT*.cube"; do
    compgen -G "$g" >/dev/null && found=1
  done
  [ $found = 1 ] && echo "  ok       Samsung Log LUT" || echo "  missing  Samsung Log LUT (only needed for Samsung Log video; see README)"
  [ $bad = 0 ] || echo "Arch: sudo pacman -S python-numpy python-pillow ffmpeg libraw libjxl   (claude: https://code.claude.com/docs/en/setup)"
  return $bad
}
[ "$1" = "--doctor" ] && { doctor; exit; }
if [ "$1" = "--cutout" ]; then   # optional subject cut-out: onnxruntime + model download
  python3 -c "import pip" 2>/dev/null || { command -v pacman >/dev/null && pacman -S --needed --noconfirm python-pip; }
  exec python3 -m openedit.matte --install "$2"
fi
doctor >/dev/null || { doctor; exit 1; }
if [ "$1" = "--window" ]; then   # phone launcher: server in the background + the UI in a Linux browser window
  if [ -z "$OPENEDIT_UPDATED" ] && [ ! -d .git ]; then   # auto-update on every launch (never over a git checkout)
    echo "Checking for updates..."
    OUT=$(python3 -m openedit.server --update 2>&1)   # offline or no token: just start the installed version
    case $OUT in *"updated to"*) echo "$OUT"; OPENEDIT_UPDATED=1 exec ./openedit.sh "$@";; esac
  fi
  # the better cut-out model installs itself on first launch (shown here; a failure never stops the app, next launch retries)
  if ! python3 -c 'from openedit import matte as m; raise SystemExit(not (m.available() and m.model_name() == "isnet-general-use"))' 2>/dev/null; then
    echo "Installing the subject cut-out (222 MB, first time only; takes a few minutes)..."
    ./openedit.sh --cutout || echo "Cut-out not installed; starting without it."
  fi
  shift; LOG="${TMPDIR:-/tmp}/openedit.log"; : > "$LOG"
  python3 -u -m openedit.server --no-browser "$@" > "$LOG" 2>&1 & SP=$!
  trap 'kill $SP 2>/dev/null' EXIT
  for _ in $(seq 40); do URL=$(grep -o 'http://[^ ]*' "$LOG" | head -1); [ -n "$URL" ] && break; kill -0 $SP 2>/dev/null || break; sleep .5; done
  if [ -z "$URL" ] && grep -q "Address already in use" "$LOG" && command -v omalauncher >/dev/null; then   # already running: just reopen it
    xdg-open "http://127.0.0.1:8765/?t=$(cat "$HOME/.config/openedit/token")"; exit
  fi
  [ -n "$URL" ] || { cat "$LOG"; echo "server did not start"; read -r -t 30; exit 1; }
  echo "OpenEdit: $URL"
  if command -v omalauncher >/dev/null; then   # phone: Android's browser has the GPU and hardware video decoding; Linux does not
    xdg-open "$URL"
    echo "Opened in your phone's browser. Keep this window open; Ctrl+C stops OpenEdit."
    wait $SP; exit
  fi
  if python3 -c 'import gi; gi.require_version("WebKit2","4.1")' 2>/dev/null; then python3 -m openedit.window "$URL"
  elif command -v firefox >/dev/null; then MOZ_ENABLE_WAYLAND=1 firefox --kiosk --new-instance "$URL"
  elif command -v chromium >/dev/null; then chromium --no-sandbox --ozone-platform=wayland --app="$URL"
  else echo "No window toolkit (pacman -S python-gobject webkit2gtk-4.1). Open this link in your phone browser instead; Ctrl+C stops the server."; wait $SP; fi
  exit
fi
exec python3 -u -m openedit.server "$@"
