# Flomfy Denoise on macOS

One universal build (Apple silicon + Intel, macOS 11 or newer) of the OpenFX plugin and the After Effects plugin,
with a Metal GPU path. Built with the Command Line Tools only: no Xcode, no Homebrew.

## Set up a Mac to build on

    xcode-select --install                              # Apple clang, the macOS SDK (Metal headers included)
    mkdir -p ~/tools && cd ~/tools                      # a portable CMake (or any CMake >= 3.21 on PATH)
    curl -LO https://github.com/Kitware/CMake/releases/download/v3.31.6/cmake-3.31.6-macos-universal.tar.gz
    tar xzf cmake-3.31.6-macos-universal.tar.gz && ln -s cmake-3.31.6-macos-universal/CMake.app/Contents/bin cmake
    /usr/bin/python3 -m pip install --user numpy        # for tools/check_ref.py
    softwareupdate --install-rosetta                    # to check the Intel half on Apple silicon (optional)

After Effects plugin: Adobe's After Effects SDK for macOS (free, Adobe Developer Console), unzipped so that
`~/ae_sdk/Examples` is its Examples folder. Remote Login on (System Settings > General > Sharing) for
`tools/release.sh`, which builds the Mac part of a release over SSH (`MAC=user@host`).

## Build and check

    export PATH=$HOME/tools/cmake:$PATH
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAE_SDK=$HOME/ae_sdk/Examples
    cmake --build build -j

    lipo -info build/FlomfyDenoise.ofx.bundle/Contents/MacOS/FlomfyDenoise.ofx      # x86_64 arm64
    python3 tools/check_ref.py --exe build/fd_cli            # Metal
    python3 tools/check_ref.py --exe build/fd_cli --cpu      # CPU
    python3 tools/check_ref.py --ae build/ae/FlomfyDenoise.plugin/Contents/MacOS/FlomfyDenoise \
        --host build/ae_host_test --bpc 32                   # After Effects plugin (stand-in host)

All must say PASS (tolerance 2e-5). On an M1: Metal 5.35e-6, CPU 8.23e-6, under Rosetta (`arch -x86_64`) 5.35e-6
and 4.34e-6. `tools/release.sh` runs these, Rosetta included.

Apple clang fuses `a * b + c` on arm64 by default, which rounds differently from the other platforms;
`-ffp-contract=off` (CMakeLists.txt) keeps arm64 in line, at no cost in speed.

## Install (testing a local build)

    sudo mkdir -p /Library/OFX/Plugins
    sudo cp -R build/FlomfyDenoise.ofx.bundle /Library/OFX/Plugins/
    sudo cp -R build/ae/FlomfyDenoise.plugin "/Library/Application Support/Adobe/Common/Plug-ins/7.0/MediaCore/"

The linker signs the binaries ad hoc, which is all macOS needs for a plugin built on the same Mac. Release
builds are stripped and signed ad hoc again (`codesign --sign -`); a downloaded copy is quarantined, see
docs/INSTALL.txt. Timings: start the host with `FLOMFY_DENOISE_TIMING=/tmp/fd_timing.log` (a file: Resolve
hides stderr), e.g. `FLOMFY_DENOISE_TIMING=/tmp/fd_timing.log open -a "DaVinci Resolve"`.

## The Metal path

- `src/fd_metal.metal`: the kernels, a kernel-for-kernel port of `src/fd_cuda.cu` (plus `k_copy`). Arguments are
  bound in the CUDA kernels' order; where CUDA passes a null pointer, a flag says whether the plane is there.
- `src/fd_metal.mm`: the host side, the steps of `denoise_cuda_once` in the same order, the same frame cache and
  retry without it.
- The kernels go into the plugin as text (`cmake/embed_text.cmake` writes `fd_metal_source.cpp`) and are
  compiled by the Metal framework the first time the GPU is used (about half a second; macOS caches it), with
  fast math off (`MTLMathModeSafe`, before macOS 15 `fastMathEnabled = NO`). The shared constants
  (`fd_internal.h`) are put in front of the source at run time, so they cannot drift.
- Memory: Apple GPUs share it with the CPU. Buffers are `MTLStorageModeShared`; frames are copied straight into
  them and results read straight out. Planes come from a pool reused within a render (the GPU runs the work in
  order, one serial encoder); buffers the CPU writes are never pooled. The frames' upload buffers are released
  after each neighbour, so they do not pile up; at 4K with frames 7 a render peaks at about 3 GB.
- Metal has no `erf`: `erf_` in the kernels (Abramowitz & Stegun 7.1.26, error below 1.5e-7) serves shadow lift.

A change to the algorithm goes into `fd_core.cpp`, `fd_cuda.cu` and `fd_metal.metal` / `fd_metal.mm` alike, and
into the Python node (Flomfy_Compositing_Pack); `tools/check_ref.py` on every platform tells whether they agree.

Speed on an M1 (8 GB), `fd_cli`, frames 7, detail 1, sharpen 0.5: 3840 x 2160 3.9 s on Metal, 20 s on the CPU;
1920 x 1080 1.6 s and 3.8 s. Most of the time is the optical flow.
