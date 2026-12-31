#!/usr/bin/env bash
# Build dist/openedit-bundle.tar.gz (code only, no sample photos) for copying to another machine, e.g. the phone.
# Includes your Samsung Log LUT if you have it (it is yours; do not share the bundle publicly).
set -e
cd "$(dirname "$(readlink -f "$0")")"
rm -rf dist/stage && mkdir -p dist/stage/openedit-app/luts
cp -r openedit openedit.sh install-phone.sh README.md LICENSE dist/stage/openedit-app/
find dist/stage -name __pycache__ -prune -exec rm -rf {} +
[ "$1" != "--release" ] && for f in samples/samsung_luts/*Samsung*Log*709*3DLUT*.cube luts/*Samsung*Log*709*3DLUT*.cube; do [ -f "$f" ] && cp "$f" dist/stage/openedit-app/luts/ && break; done
chmod +x dist/stage/openedit-app/*.sh
OUT=dist/openedit-bundle.tar.gz
[ "$1" = "--release" ] && OUT="dist/openedit-v$(cat openedit/VERSION).tar.gz"
tar -C dist/stage -czf "$OUT" openedit-app && rm -rf dist/stage
[ "$1" = "--release" ] && (cd dist && sha256sum "$(basename "$OUT")" > "$(basename "$OUT").sha256")
echo "Built: $PWD/$OUT"
