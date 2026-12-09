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
- Float, half (Flame), 16-bit and 8-bit; RGB or RGBA (alpha passes through).
- Mask input (general context: Nuke, Flame) with `invert mask`; `mix`.

Frames are only requested inside the source clip's range (hosts that hold the first / last frame would
otherwise hand over copies, which look noise-free).

## Build (Linux)

    cmake -S . -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
    cmake --build build -j

gives `build/FlomfyDenoise.ofx.bundle`. `-DFD_CUDA=OFF` builds the CPU path only.
The OpenFX SDK is a submodule in `external/openfx` (AcademySoftwareFoundation/openfx, BSD): clone with `--recursive`, or run `git submodule update --init`.

Built with gcc 11 (RHEL / Rocky 9: the VFX Reference Platform 2024-2025 compiler). The CUDA runtime is
linked statically; the GPU needs an NVIDIA driver that supports CUDA 13 (R580 or newer), Turing (RTX 20xx)
or newer. Without a usable GPU the plugin runs on the CPU (about 6x slower). `FLOMFY_DENOISE_CPU=1`
forces the CPU, `FLOMFY_DENOISE_GPU=<n>` picks the GPU.

## Install

A ready-built bundle is in `dist/FlomfyDenoise.ofx.bundle` (Linux x86-64, Rocky 9, CUDA + CPU), so a
machine without a compiler (the Flame boxes) only needs the repository. `tools/make_dist.sh` refreshes it
from `build/`; `dist/FlomfyDenoise.ofx.bundle/BUILT_FROM` names the commit it was built from.


Copy `FlomfyDenoise.ofx.bundle` to `/usr/OFX/Plugins` (all hosts), or add its folder to `OFX_PLUGIN_PATH`.
In Nuke it is `OFXcom.flomfy.FlomfyDenoise_v1`, in the Flomfy menu group.

## Speed (RTX 4060, 3840 x 1816, frames 7)

GPU about 1 s a frame (Nuke: 1.5 s including EXR read / write), CPU about 6 s.

## Test driver

    build/fd_cli in.raw out.raw <ref> <frames> <amount> <chroma> <tolerance> <shadow_lift>

(in.raw: int32 n, h, w, then n*h*w*3 float32 frames). See tools/parity.py (run from a scratch folder holding clip.raw) for the comparison with the
Python node.
