#!/bin/bash
# Build, check and package a release: the OpenFX plugin for Linux and Windows, the After Effects plugin for
# Windows. Linux is built here, Windows in the Windows VM over SSH (tools/windows, ~/VMs/flomfy-win).
#
#   tools/release.sh v1.0.0            build + check everything, write release/v1.0.0/ (zips, SHA256SUMS.txt)
#   tools/release.sh v1.0.0 --upload   upload what release/v1.0.0/ holds as a DRAFT GitHub release; builds nothing
#
# Building needs a clean, committed tree (the packages say which commit they are). Every build is checked
# against tests/data before it is packaged (the VM has no GPU: Windows is checked on the CPU path).
# Uploading checks the packages against SHA256SUMS.txt, tags the commit they were built from (it must be
# pushed), and uses docs/releases/<tag>.md as the description, with the checksums added below it. If the
# draft is there already, only its description is updated (its files are left as they are).
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=${1:?usage: tools/release.sh vX.Y.Z [--upload]}
UPLOAD=${2:-}
[[ $TAG =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "tag must look like v1.2.3"; exit 1; }
OUT=release/$TAG
step() { printf '\n== %s\n' "$*"; }

if [ "$UPLOAD" = --upload ]; then
  NOTES=docs/releases/$TAG.md
  [ -f "$NOTES" ] || { echo "write the release description first: $NOTES"; exit 1; }
  [ -f "$OUT/SHA256SUMS.txt" ] || { echo "no packages in $OUT: run tools/release.sh $TAG first"; exit 1; }
  step "Check the packages"
  (cd "$OUT" && sha256sum -c SHA256SUMS.txt)
  REV=$(unzip -p "$OUT/FlomfyDenoise-$TAG-AfterEffects-Windows.zip" BUILT_FROM | awk '{print $2}')
  for z in "$OUT"/*.zip; do  # every platform in every zip: the same commit
    if unzip -p "$z" '*BUILT_FROM' | awk -v r="$REV" '$2 != r {bad=1} END {exit !bad}'; then
      echo "$z was not built from $REV"; exit 1
    fi
  done
  echo "built from $REV"
  git fetch -q origin
  [ -n "$(git branch -r --contains "$REV" 2>/dev/null)" ] || { echo "push $REV first"; exit 1; }
  BODY=$(mktemp)
  trap 'rm -f "$BODY"' EXIT
  {
    cat "$NOTES"
    echo
    echo "---"
    echo
    echo "Built from $REV. Check a download against SHA256SUMS.txt:"
    echo '`sha256sum -c SHA256SUMS.txt` (Linux), `Get-FileHash <zip>` (Windows PowerShell).'
    echo
    echo '```'
    cat "$OUT/SHA256SUMS.txt"
    echo '```'
  } > "$BODY"
  if gh release view "$TAG" > /dev/null 2>&1; then
    step "Update the description of release $TAG"
    gh release edit "$TAG" --notes-file "$BODY" > /dev/null
    echo "Description updated (files unchanged)."
    exit 0
  fi
  step "Tag and upload (draft)"
  if git rev-parse -q --verify "refs/tags/$TAG" > /dev/null; then
    [ "$(git rev-parse "$TAG^{commit}")" = "$REV" ] || { echo "tag $TAG is not on $REV"; exit 1; }
  else
    git tag -a "$TAG" -m "Flomfy Denoise $TAG" "$REV"
  fi
  git push -q origin "$TAG"
  gh release create "$TAG" --draft --verify-tag --title "Flomfy Denoise $TAG" --notes-file "$BODY" \
    "$OUT"/*.zip "$OUT/SHA256SUMS.txt"
  echo "Draft release made: check it, then publish it on GitHub."
  exit 0
fi

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then echo "commit your changes first"; exit 1; fi
if gh release view "$TAG" > /dev/null 2>&1; then  # its packages are uploaded: a rebuild would not match them
  echo "release $TAG is on GitHub already: build a new version (or delete that draft first)"; exit 1
fi
REV=$(git rev-parse HEAD)
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
VM=${VM:-$HOME/VMs/flomfy-win}
WIN="ssh -q -o BatchMode=yes -o UserKnownHostsFile=$VM/ssh/known_hosts -i $VM/ssh/id_ed25519 -p 2222 flomfy@127.0.0.1"
B=build-release
rm -rf "$OUT" "$B" build-win
mkdir -p "$OUT"
step "Linux: build"
cmake -S . -B $B -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$NVCC" > $B.log
cmake --build $B -j "$(nproc)" >> $B.log
step "Linux: check (GPU, CPU)"
python3 tools/check_ref.py --exe $B/fd_cli | tail -1
python3 tools/check_ref.py --exe $B/fd_cli --cpu | tail -1

step "Windows: build (VM)"
$WIN 'Remove-Item -Recurse -Force C:\build\release -ErrorAction SilentlyContinue; powershell -NoProfile -ExecutionPolicy Bypass -File \\host.lan\Data\tools\windows\build.ps1 -Build C:\build\release' | tail -1
step "Windows: check (CPU; OpenFX test driver, After Effects plugin at 32 / 16 / 8 bits)"
$WIN '$py = "C:\Program Files\Python312\python.exe"; cd C:\src\Flomfy_Denoise_OFX
& $py tools\check_ref.py --exe C:\build\release\fd_cli.exe --cpu | Select-Object -Last 1; if ($LASTEXITCODE) { exit 1 }
& $py tools\check_ref.py --ae C:\build\release\ae\FlomfyDenoise.aex --host C:\build\release\ae_host_test.exe --bpc 32 --cpu | Select-Object -Last 1; if ($LASTEXITCODE) { exit 1 }
& $py tools\ae_quant_check.py C:\build\release\fd_cli.exe C:\build\release\ae_host_test.exe C:\build\release\ae\FlomfyDenoise.aex tests\data | Select-Object -Last 1; if ($LASTEXITCODE) { exit 1 }'

step "Package"
NAME=FlomfyDenoise-$TAG
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
# OpenFX: one bundle, Linux and Windows side by side
bundle=$STAGE/ofx/FlomfyDenoise.ofx.bundle
mkdir -p "$bundle/Contents/Linux-x86-64" "$bundle/Contents/Win64" "$bundle/Contents/Resources"
strip --strip-unneeded -o "$bundle/Contents/Linux-x86-64/FlomfyDenoise.ofx" $B/FlomfyDenoise.ofx.bundle/Contents/Linux-x86-64/FlomfyDenoise.ofx
cp build-win/FlomfyDenoise.ofx.bundle/Contents/Win64/FlomfyDenoise.ofx "$bundle/Contents/Win64/"
chmod 755 "$bundle/Contents/"*/FlomfyDenoise.ofx
cp licenses/LICENSE.txt licenses/THIRD_PARTY_NOTICES.txt "$bundle/Contents/Resources/"
printf 'Linux-x86-64 %s\nWin64 %s\n' "$REV" "$REV" > "$bundle/BUILT_FROM"
cp docs/INSTALL.txt "$STAGE/ofx/"
(cd "$STAGE/ofx" && zip -r -X -q "$OLDPWD/$OUT/$NAME-OpenFX-Linux-Windows.zip" .)
# After Effects / Premiere Pro, Windows
mkdir -p "$STAGE/ae"
cp build-win/FlomfyDenoise.aex licenses/LICENSE.txt licenses/THIRD_PARTY_NOTICES.txt docs/INSTALL.txt "$STAGE/ae/"
printf 'Win64 %s\n' "$REV" > "$STAGE/ae/BUILT_FROM"
(cd "$STAGE/ae" && zip -r -X -q "$OLDPWD/$OUT/$NAME-AfterEffects-Windows.zip" .)
(cd "$OUT" && sha256sum ./*.zip | sed 's| \./| |' > SHA256SUMS.txt && cat SHA256SUMS.txt)

printf '\nPackages in %s. Upload as a draft release: tools/release.sh %s --upload\n' "$OUT" "$TAG"
