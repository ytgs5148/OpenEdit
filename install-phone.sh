#!/usr/bin/env bash
# Run INSIDE the Arch Linux terminal (Omalauncher's Arch ARM, or any Arch). Installs what OpenEdit needs, once.
set -e
cd "$(dirname "$(readlink -f "$0")")"
SUDO=""; [ "$(id -u)" != 0 ] && command -v sudo >/dev/null && SUDO="sudo"
echo "== packages (python, numpy, Pillow, ffmpeg, LibRaw, libjxl, GTK/WebKit for the app window)"
$SUDO pacman -Syu --needed --noconfirm python python-numpy python-pillow ffmpeg libraw libjxl libheif curl tar python-gobject webkit2gtk-4.1
if ! command -v claude >/dev/null; then
  echo "== Claude Code (official installer: https://claude.ai/install.sh)"
  curl -fsSL https://claude.ai/install.sh | bash || echo "installer failed: try  pacman -S nodejs npm && npm i -g @anthropic-ai/claude-code"
fi
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$HOME/.local/bin:$PATH"; grep -qs '\.local/bin' ~/.bashrc || echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc;; esac
chmod +x openedit.sh
D="$HOME/.local/share/applications"; mkdir -p "$D"
cat > "$D/openedit.desktop" <<DESK
[Desktop Entry]
Type=Application
Name=OpenEdit
Comment=Colour grading with Claude
Exec=$PWD/openedit.sh --window
Path=$PWD
Icon=$PWD/openedit/assets/icon.png
Terminal=true
Categories=Graphics;
DESK
echo; ./openedit.sh --doctor || true
cat <<'N'

Next (once): run  claude  and log in (it prints a URL; open it in your phone browser and paste the code back).
Then tap OpenEdit in the launcher (it opens in its own window).
N
