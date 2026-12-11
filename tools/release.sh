#!/bin/bash
# Build, check and package a release: the OpenFX plugin for Linux, Windows and macOS, the After Effects plugin
# for Windows and macOS. Linux is built here, Windows in the Windows VM over SSH (tools/windows, ~/VMs/flomfy-win),
# macOS on a Mac over SSH (MAC=user@host, default the M1; it needs CMake in ~/tools/cmake, numpy and the After
# Effects SDK in ~/ae_sdk/Examples: see docs/MAC.md).
#
#   tools/release.sh v1.0.0            build + check everything, write release/v1.0.0/ (zips, SHA256SUMS.txt)
#   tools/release.sh v1.0.0 --upload   upload what release/v1.0.0/ holds as a DRAFT GitHub release; builds nothing
#
# Building needs a clean, committed tree (the packages say which commit they are). Every build is checked
# against tests/data before it is packaged (the VM has no GPU: Windows is checked on the CPU path; the Mac on
# Metal and the CPU, natively and under Rosetta).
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
  REV=$(unzip -p "$OUT/FlomfyDenoise-$TAG-AfterEffects.zip" BUILT_FROM | awk 'NR == 1 {print $2}')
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
MAC=${MAC:-omasta@nb-omasta01.local}
MSSH="ssh -q -o BatchMode=yes -o ConnectTimeout=10 $MAC"
$WIN 'exit 0' || { echo "the Windows VM is not reachable (start it: $VM/start.sh)"; exit 1; }
$MSSH true || { echo "the Mac ($MAC) is not reachable: wake it, Remote Login on"; exit 1; }
B=build-release
rm -rf "$OUT" "$B" build-win build-mac
mkdir -p "$OUT" build-mac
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

step "macOS: build (universal arm64 + x86_64; $MAC)"
# exactly the commit: its files and the OpenFX SDK's, nothing else from this folder
$MSSH 'rm -rf ~/fd_release && mkdir -p ~/fd_release/external/openfx'
git archive HEAD | $MSSH 'tar xf - -C ~/fd_release'
git -C external/openfx archive HEAD | $MSSH 'tar xf - -C ~/fd_release/external/openfx'
$MSSH 'bash -s' <<'MAC_BUILD'
set -euo pipefail
export PATH=$HOME/tools/cmake:$PATH
cd ~/fd_release
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAE_SDK=$HOME/ae_sdk/Examples > build.log 2>&1 &&
  cmake --build build -j "$(sysctl -n hw.ncpu)" >> build.log 2>&1 || { tail -30 build.log; exit 1; }
lipo -info build/FlomfyDenoise.ofx.bundle/Contents/MacOS/FlomfyDenoise.ofx
MAC_BUILD
step "macOS: check (Metal and CPU; arm64 and x86_64 under Rosetta; After Effects plugin at 32 / 16 / 8 bits)"
$MSSH 'bash -s' <<'MAC_CHECK'
set -euo pipefail
cd ~/fd_release
P=/usr/bin/python3
AE=build/ae/FlomfyDenoise.plugin/Contents/MacOS/FlomfyDenoise
for t in fd_cli ae_host_test; do printf '#!/bin/sh\nexec arch -x86_64 %s "$@"\n' "$PWD/build/$t" > build/${t}_x86; chmod +x build/${t}_x86; done
$P tools/check_ref.py --exe build/fd_cli | tail -1
$P tools/check_ref.py --exe build/fd_cli --cpu | tail -1
$P tools/check_ref.py --exe build/fd_cli_x86 | tail -1
$P tools/check_ref.py --exe build/fd_cli_x86 --cpu | tail -1
$P tools/check_ref.py --ae $AE --host build/ae_host_test --bpc 32 | tail -1
$P tools/check_ref.py --ae $AE --host build/ae_host_test_x86 --bpc 32 | tail -1
$P tools/ae_quant_check.py build/fd_cli build/ae_host_test $AE tests/data | tail -1
MAC_CHECK
step "macOS: strip, sign (ad hoc) and fetch"
$MSSH 'bash -s' <<'MAC_PACK'
set -euo pipefail
cd ~/fd_release/build
rm -rf pkg && mkdir pkg && cp -R FlomfyDenoise.ofx.bundle ae/FlomfyDenoise.plugin pkg/
strip -x pkg/FlomfyDenoise.ofx.bundle/Contents/MacOS/FlomfyDenoise.ofx pkg/FlomfyDenoise.plugin/Contents/MacOS/FlomfyDenoise
# the OpenFX binary on its own, not as the bundle's: the release bundle gets the Linux and Windows folders
# beside it, which would break a seal over the bundle's files
ofx=pkg/FlomfyDenoise.ofx.bundle/Contents/MacOS/FlomfyDenoise.ofx
cp "$ofx" pkg/standalone.ofx && codesign --force --sign - --identifier com.flomfy.FlomfyDenoise pkg/standalone.ofx && mv pkg/standalone.ofx "$ofx"
codesign --force --deep --sign - pkg/FlomfyDenoise.plugin
codesign --verify --deep pkg/FlomfyDenoise.plugin
MAC_PACK
$MSSH 'tar cf - -C ~/fd_release/build/pkg .' | tar xf - -C build-mac

step "Package"
NAME=FlomfyDenoise-$TAG
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
# OpenFX: one bundle, Linux, Windows and macOS side by side
bundle=$STAGE/ofx/FlomfyDenoise.ofx.bundle
mkdir -p "$bundle/Contents/Linux-x86-64" "$bundle/Contents/Win64" "$bundle/Contents/MacOS" "$bundle/Contents/Resources"
strip --strip-unneeded -o "$bundle/Contents/Linux-x86-64/FlomfyDenoise.ofx" $B/FlomfyDenoise.ofx.bundle/Contents/Linux-x86-64/FlomfyDenoise.ofx
cp build-win/FlomfyDenoise.ofx.bundle/Contents/Win64/FlomfyDenoise.ofx "$bundle/Contents/Win64/"
cp build-mac/FlomfyDenoise.ofx.bundle/Contents/MacOS/FlomfyDenoise.ofx "$bundle/Contents/MacOS/"
cp build-mac/FlomfyDenoise.ofx.bundle/Contents/Info.plist "$bundle/Contents/"
chmod 755 "$bundle/Contents/"*/FlomfyDenoise.ofx
cp licenses/LICENSE.txt licenses/THIRD_PARTY_NOTICES.txt "$bundle/Contents/Resources/"
printf 'Linux-x86-64 %s\nWin64 %s\nMacOS %s\n' "$REV" "$REV" "$REV" > "$bundle/BUILT_FROM"
cp docs/INSTALL.txt "$STAGE/ofx/"
(cd "$STAGE/ofx" && zip -r -X -y -q "$OLDPWD/$OUT/$NAME-OpenFX.zip" .)
# After Effects / Premiere Pro: Windows and macOS side by side
mkdir -p "$STAGE/ae/Windows" "$STAGE/ae/macOS"
cp build-win/FlomfyDenoise.aex "$STAGE/ae/Windows/"
cp -R build-mac/FlomfyDenoise.plugin "$STAGE/ae/macOS/"
cp licenses/LICENSE.txt licenses/THIRD_PARTY_NOTICES.txt docs/INSTALL.txt "$STAGE/ae/"
printf 'Win64 %s\nMacOS %s\n' "$REV" "$REV" > "$STAGE/ae/BUILT_FROM"
(cd "$STAGE/ae" && zip -r -X -y -q "$OLDPWD/$OUT/$NAME-AfterEffects.zip" .)
(cd "$OUT" && sha256sum ./*.zip | sed 's| \./| |' > SHA256SUMS.txt && cat SHA256SUMS.txt)

printf '\nPackages in %s. Upload as a draft release: tools/release.sh %s --upload\n' "$OUT" "$TAG"
