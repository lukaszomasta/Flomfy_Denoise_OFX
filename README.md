# Flomfy Denoise (OpenFX)

Temporal + wavelet grain/noise removal as an OpenFX plugin, the same algorithm as the ComfyUI node
FlomfyComp Denoise (Flomfy_Compositing_Pack/flomfy_comp/denoise.py). Given the same frames, both give the
same pixels (checked in Nuke 17 against the test driver: identical; against the Python node: within 1e-5).

- The `frames` frames either side are moved onto each frame (optical flow, coarse-to-fine Lucas-Kanade)
  and averaged where they agree (`motion tolerance`).
- What noise is left is filtered at four scales of detail, in two passes (`amount`, `chroma`).
- The noise is measured on the difference to the nearest frame, so texture is not taken for noise.
- Neighbouring frames are resampled bicubic (cubic convolution), keeping ~96% of their fine detail
  where bilinear kept ~76%.
- `detail` gives back removed detail that is surely picture: detail that lines up (edges, hair) or that
  the two nearest frames show too. Grain fails both tests, so it stays out.
- `sharpen` / `sharpen size` sharpen brightness where detail stands well above the noise left (flat areas
  and leftover grain are not sharpened); `halo` limits bright / dark rims (0: none).
- `shadow lift` lowers shadows lifted by noise clipped at black. `output` noise shows what is removed.
  Values at or below 0 (ACES / log plates) are lowered no more than one just above 0.
- NaN / infinite pixels in the plate are read as 0, so they only touch their neighbourhood; the pixel itself
  comes out as it went in.
- Float, half (Flame), 16-bit and 8-bit; RGB or RGBA (alpha passes through).
- Mask input (general context: Nuke, Flame) with `invert mask`; `mix`.
- `keep frames on GPU`: the frames stay on the GPU between renders, so a sequence render uploads one new
  frame per frame instead of 2 x frames + 1. Each frame is still read from the input and hashed, and only
  a frame whose pixels match a kept one is reused, so an upstream change is never missed. Costs GPU memory
  (2 x frames + 1 frames of RGB: ~1.2 GB at 4K float, frames 7); if the GPU runs short the kept frames are
  dropped and the render runs again without them. Off by default.

Frames are only requested inside the source clip's range (hosts that hold the first / last frame would
otherwise hand over copies, which look noise-free), as long as the frame being rendered is inside it: JOS
reports the project's range, which a plate need not share.

## Platforms

| | GPU path | Built on | Notes |
| --- | --- | --- | --- |
| Linux x86-64 | CUDA | Rocky 9, gcc 11, CUDA 13.0 | the Flame boxes' platform |
| Windows x64 | CUDA | Visual Studio 2022 Build Tools, CUDA 13.0.1 (`tools/windows`) | C++ runtime linked in |
| macOS (universal: Apple silicon + Intel) | Metal | Apple clang, Command Line Tools only (`docs/MAC.md`) | macOS 11 or newer |

The CUDA runtime is linked in; the GPU needs an NVIDIA driver that supports CUDA 13 (R580 or newer), Turing
(RTX 20xx) or newer. On macOS the Metal path runs on any Metal GPU; its kernels (`src/fd_metal.metal`) are built
into the plugin as text and compiled the first time it renders (about half a second), so building it needs no
Xcode. Without a usable GPU the plugin runs on the CPU (about 6x slower). `FLOMFY_DENOISE_CPU=1` forces the CPU,
`FLOMFY_DENOISE_GPU=<n>` picks the GPU.

The OpenFX SDK is a submodule in `external/openfx` (AcademySoftwareFoundation/openfx, BSD): clone with
`--recursive`, or run `git submodule update --init`.

## Build

Linux:

    cmake -S . -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
    cmake --build build -j

Built with gcc 11 (RHEL / Rocky 9: the VFX Reference Platform 2024-2025 compiler). `-DFD_CUDA=OFF` builds the
CPU path only.

Windows: `tools/windows/setup_toolchain.ps1` (once, as administrator) installs the compilers;
`tools/windows/build.ps1` builds (from a Visual Studio x64 prompt the Linux commands work too, with
`-G Ninja`).

macOS: `cmake -S . -B build && cmake --build build -j` (see `docs/MAC.md`).

Each gives `build/FlomfyDenoise.ofx.bundle` with its platform's folder. Check a build with
`python3 tools/check_ref.py --exe <fd_cli>` (`--cpu` for the CPU path): it compares the test driver's output on
the clips in `tests/data` with references made on Linux. The clips are synthetic (no real footage): made in
Nuke by `tests/synth/make_plate.py` (procedural texture, motion, Grain2 grain) and `tests/synth/to_raw.py`.

## Install

Download the zip from the repository's **Releases** page and check it against the release's `SHA256SUMS.txt`
(see the release notes and `SECURITY.md`). It holds `FlomfyDenoise.ofx.bundle` with every platform side by side
(`Contents/Linux-x86-64`, `Contents/Win64`, `Contents/MacOS`); each host loads its own. `BUILT_FROM` names the
commit it was built from.

Copy the whole `FlomfyDenoise.ofx.bundle` folder to the OpenFX folder (or add its folder to `OFX_PLUGIN_PATH`):

- Linux: `/usr/OFX/Plugins`
- Windows: `C:\Program Files\Common Files\OFX\Plugins` (needs administrator; else `OFX_PLUGIN_PATH`, which
  Nuke reads)
- macOS: `/Library/OFX/Plugins`; the download is quarantined: `sudo xattr -dr com.apple.quarantine <bundle>`

In Nuke it is `OFXcom.flomfy.FlomfyDenoise_v1`, in the Flomfy menu group. The licence (MIT) and third-party
notices are in `Contents/Resources`.

### Making a release

Releases are built on the maintainer's machines and each build checked with `tools/check_ref.py`:
`tools/release.sh v1.1.0` builds Linux here, Windows in a VM and macOS on a Mac (both over SSH) from the same
commit, checks them, and packages them into `release/v1.1.0/`; `tools/release.sh v1.1.0 --upload` then uploads
those packages, unchanged, as a **draft** release described by `docs/releases/v1.1.0.md` (run again, it only
updates the description). Test the draft, then publish it on GitHub. Published releases cannot be changed
(immutable releases). A local bundle from your own builds: `tools/make_dist.sh` (Linux, macOS) and
`tools/make_dist.ps1` (Windows) put their platform into `dist/` (not in git).

## After Effects / Premiere Pro

A separate plugin with the same denoise and settings (`src/ae`), for After Effects (which has no OpenFX) and
Premiere Pro. 8, 16 and 32 bits a channel; multi-frame rendering. `Mask layer`: the result is mixed in by
that layer's luminance (`Invert mask` flips it). `Keep frames on GPU` is one cache shared by all instances.

Build: Adobe's After Effects SDK (free, from the Adobe Developer Console; not in this repository), then
`-DAE_SDK=<AfterEffectsSDK/Examples>` on the cmake line (Windows: `tools/windows/build.ps1 -AeSdk <path>`).
Gives `build/ae/FlomfyDenoise.aex` (Windows) or `build/ae/FlomfyDenoise.plugin` (macOS).

Install (needs administrator; After Effects and Premiere both read this folder):

- Windows: `C:\Program Files\Adobe\Common\Plug-ins\7.0\MediaCore`
- macOS: `/Library/Application Support/Adobe/Common/Plug-ins/7.0/MediaCore`

It is under Effect > Flomfy > Flomfy Denoise. Check a build without After Effects:
`python3 tools/check_ref.py --ae <plugin> --host build/ae_host_test --bpc 32` (a stand-in host that runs the
plugin the way After Effects does).

## Speed (RTX 4060, 3840 x 1816, frames 7, detail 1, sharpen 0.5)

Nuke 17, half-float EXR plate, a frame after the first: 0.92 s, 0.82 s with `keep frames on GPU`
(the version before took 1.7 s). CPU about 6 s.

Apple M1 (8 GB), `fd_cli` on a 3840 x 2160 float clip, the same settings: 3.9 s on Metal, 20 s on the CPU
(1920 x 1080: 1.6 s and 3.8 s).

The host's images go to the GPU as they are (8-bit, 16-bit, half or float, RGB; alpha left out) through
pinned memory, and are converted there; the noise statistics download only the ~400k pixels they sample.

`FLOMFY_DENOISE_TIMING=1` prints each render's time per stage to stderr (any other value: a file the lines
are appended to, for hosts that hide stderr), e.g.

    [FlomfyDenoise] frame 114 total 0.905 s | fetch 0.230 wait 0.016 hash 0.032 upload 0.023 stats 0.086
    flow 0.322 temporal 0.043 spatial 0.130 download 0.014 free 0.000 write 0.009 | cache 14 hits 1 uploads | gpu

fetch is the host handing over the frames; the GPU is waited for at each stage while timing, so the total is
a little above an untimed render.

## Test driver

    build/fd_cli in.raw out.raw <ref> <frames> <amount> <chroma> <tolerance> <shadow_lift> [threads [detail sharpen size halo]]

(in.raw: int32 n, h, w, then n*h*w*3 float32 frames; `FD_CLI_REPEAT=n` denoises n times in one process). The comparison with the Python node: `python tools/parity.py <Flomfy_Compositing_Pack> "<plate.*.exr>"`
(run from a scratch folder: it writes clip.raw and out.raw there; `--help` for the options).

## Licence

MIT (`LICENSE`, also `licenses/LICENSE.txt`): free to use, change and share, commercially too, with the notice
kept. Third-party code: `licenses/THIRD_PARTY_NOTICES.txt` (OpenFX: BSD-3-Clause; NVIDIA CUDA runtime).
