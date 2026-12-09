#!/bin/sh
# Copy the built bundle to dist/ (stripped), ready to install: dist/FlomfyDenoise.ofx.bundle
set -e
cd "$(dirname "$0")/.."
src=build/FlomfyDenoise.ofx.bundle/Contents/Linux-x86-64/FlomfyDenoise.ofx
dst=dist/FlomfyDenoise.ofx.bundle/Contents/Linux-x86-64
[ -f "$src" ] || { echo "build first: cmake --build build"; exit 1; }
mkdir -p "$dst"
strip --strip-unneeded -o "$dst/FlomfyDenoise.ofx" "$src"
echo "$(git rev-parse --short HEAD 2>/dev/null || echo unknown)" > dist/FlomfyDenoise.ofx.bundle/BUILT_FROM
ls -la "$dst"
