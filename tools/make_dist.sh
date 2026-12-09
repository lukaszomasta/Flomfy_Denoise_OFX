#!/bin/sh
# Copy this platform's build into dist/FlomfyDenoise.ofx.bundle (Linux or macOS; Windows: tools/make_dist.ps1).
# Only this platform's folder and its line in BUILT_FROM change: the bundle holds every platform side by side.
set -e
cd "$(dirname "$0")/.."
case "$(uname -s)" in
  Linux) arch=Linux-x86-64 ;;
  Darwin) arch=MacOS ;;
  *) echo "Linux or macOS only (Windows: tools/make_dist.ps1)"; exit 1 ;;
esac
bundle=dist/FlomfyDenoise.ofx.bundle
src=build/FlomfyDenoise.ofx.bundle/Contents/$arch/FlomfyDenoise.ofx
dst=$bundle/Contents/$arch
[ -f "$src" ] || { echo "build first: cmake --build build"; exit 1; }
mkdir -p "$dst" "$bundle/Contents/Resources"
if [ "$arch" = MacOS ]; then
  strip -x -o "$dst/FlomfyDenoise.ofx" "$src"
  codesign --force --sign - "$dst/FlomfyDenoise.ofx"  # Apple silicon loads only signed code (ad hoc here)
  cp build/FlomfyDenoise.ofx.bundle/Contents/Info.plist "$bundle/Contents/Info.plist"
else
  strip --strip-unneeded -o "$dst/FlomfyDenoise.ofx" "$src"
fi
cp licenses/LICENSE.txt licenses/THIRD_PARTY_NOTICES.txt "$bundle/Contents/Resources/"
# BUILT_FROM: one line per platform, "<platform> <commit>" (+dirty when built from uncommitted changes)
rev=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
[ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && rev="$rev+dirty"
touch "$bundle/BUILT_FROM"
grep -v -e "^$arch " -e '^[0-9a-f]\{7,\}$' "$bundle/BUILT_FROM" > "$bundle/BUILT_FROM.new" || true
echo "$arch $rev" >> "$bundle/BUILT_FROM.new"
sort "$bundle/BUILT_FROM.new" > "$bundle/BUILT_FROM"
rm "$bundle/BUILT_FROM.new"
ls -la "$dst"
cat "$bundle/BUILT_FROM"
