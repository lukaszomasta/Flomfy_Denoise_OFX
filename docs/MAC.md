# Flomfy Denoise on macOS: build, test, Metal port

Instructions for a Claude Code session on the Mac (Apple M1), working with the repository's owner.
Two jobs, in order: **1. the CPU build** (works as it is), **2. the Metal GPU path** (new code).

Read `README.md` first: it describes the plugin and its settings.

## Ground rules

- **Never change what the plugin computes.** The algorithm is shared with the Linux CPU path, the CUDA path and
  a Python node (in another repository, not on this Mac). The Mac's job is to build it and to port the GPU path,
  not to tune it. If a result differs from the reference, the port is wrong, not the reference.
- Work on a branch (`git switch -c mac`). Commit and push only when the owner says so.
- Keep scratch files (test renders, temporary scripts) in `scratch/` (it is in `.gitignore`).
- The owner tests in Nuke and DaVinci Resolve. After Effects is out of scope.

## 0. Set up

    xcode-select --install                 # compilers (Apple clang)
    brew install cmake gh                  # Homebrew: https://brew.sh
    gh auth login                          # the repository is private
    gh repo clone lukaszomasta/Flomfy_Denoise_OFX -- --recursive
    cd Flomfy_Denoise_OFX
    python3 -m pip install --user numpy    # for tools/check_ref.py

For the Metal part, the full Xcode is needed (App Store), not only the command line tools: the Metal shader
compiler (`xcrun metal`) comes with it. On recent Xcode it is a separate download:
`xcodebuild -downloadComponent MetalToolchain`. Check with `xcrun -sdk macosx metal --version`.

## 1. CPU build

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release     # universal (arm64 + x86_64), no CUDA on macOS
    cmake --build build -j

Check:

    lipo -info build/FlomfyDenoise.ofx.bundle/Contents/MacOS/FlomfyDenoise.ofx   # x86_64 arm64
    otool -L build/FlomfyDenoise.ofx.bundle/Contents/MacOS/FlomfyDenoise.ofx     # only libc++ / libSystem
    python3 tools/check_ref.py --exe build/fd_cli --cpu                          # must say PASS

`check_ref.py` runs the test driver on two small clips in `tests/data` (one normal, one with negative blacks
and NaN / infinite pixels) in 8 settings each, and compares with outputs made on Linux. Differences up to
~1e-6 are normal (another compiler, fused multiply-add on arm64); the tolerance is 2e-5.

Code that does not compile with Apple clang: fix it in a way that keeps gcc (Linux) and MSVC (Windows) building,
and keeps the output unchanged (`check_ref.py` on every platform).

### Install and test

    sudo mkdir -p /Library/OFX/Plugins
    sudo cp -R build/FlomfyDenoise.ofx.bundle /Library/OFX/Plugins/
    sudo xattr -dr com.apple.quarantine /Library/OFX/Plugins/FlomfyDenoise.ofx.bundle   # if it came as a download

Restart Nuke / Resolve; the node is FlomfyDenoise (Nuke: `OFXcom.flomfy.FlomfyDenoise_v1`). For timings set
`FLOMFY_DENOISE_TIMING=/tmp/fd_timing.log` (a file: Resolve hides stderr) before starting the host; each render
adds a line with the time per stage.

Expected on an M1, CPU only: several seconds a 4K frame (Linux, 20 threads: ~6 s).

### Into dist/

    sh tools/make_dist.sh      # strips, signs ad hoc, writes Contents/MacOS and its line in BUILT_FROM

The bundle in `dist/` holds every platform side by side (`Contents/Linux-x86-64`, `Contents/Win64`,
`Contents/MacOS`); the script changes only the Mac's part. Commit `dist/` together with the commit it was built
from (BUILT_FROM names it).

## 1b. After Effects plugin

The After Effects SDK for macOS is a separate download (Adobe Developer Console, Adobe ID); unzip it outside the
repository and add `-DAE_SDK=<AfterEffectsSDK/Examples>` to the cmake line. It builds
`build/ae/FlomfyDenoise.plugin` (the PiPL resource is compiled with `xcrun Rez`, see `cmake/ae.cmake`; not yet
tried on a Mac, so that step may need fixing) and `build/ae_host_test`. Check:

    python3 tools/check_ref.py --ae build/ae/FlomfyDenoise.plugin/Contents/MacOS/FlomfyDenoise \
        --host build/ae_host_test --bpc 32 --cpu

Install: copy the `.plugin` to `/Library/Application Support/Adobe/Common/Plug-ins/7.0/MediaCore`, sign it ad hoc
(`codesign --force --deep --sign - <plugin>`), clear quarantine as for the OpenFX bundle.

## 2. Metal GPU path

### What exists

- `src/fd_core.cpp`: the CPU path. Reference for every step.
- `src/fd_cuda.cu`: the CUDA path (Linux / Windows), ~1250 lines: 39 kernels, all simple per-pixel (or
  per-row / per-column) work: no shared memory, no atomics, no warp functions. **The Metal port follows this
  file kernel for kernel**, with the same steps in the same order.
- `src/fd_internal.h`: the GPU hook. A GPU file defines `gpu_available()`, `denoise_gpu()` and the
  `FrameCache` class (declared in `fd_core.h`); `fd_nogpu.cpp` is the "no GPU" version. On macOS the Metal
  files replace `fd_nogpu.cpp` in CMake.
- `src/fd_timing.h`: stage timing (`FLOMFY_DENOISE_TIMING`). Mark the same stages as `fd_cuda.cu` (`tmark`).

### Files to add

- `src/fd_metal.metal`: the kernels (Metal Shading Language).
- `src/fd_metal.mm`: the host side (Objective-C++): device, queue, buffers, the steps of `denoise_cuda_once`,
  the frame cache, the retry without cache.
- CMake: `option(FD_METAL ... ON)` on APPLE. Compile the `.metal` file to a `.metallib` with a custom command
  (`xcrun -sdk macosx metal -c ... -o x.air`, `xcrun -sdk macosx metallib x.air -o x.metallib`), embed the bytes
  in the plugin (generate a `.cpp` holding an array, or link with `-sectcreate`), load with
  `newLibraryWithData:`. Embedding keeps the plugin one file; no path lookups at run time.
  Link `-framework Metal -framework Foundation`. Universal build: the `.mm` compiles for both architectures;
  the metallib is the same for both.

### Translating CUDA to Metal

| CUDA (fd_cuda.cu) | Metal |
| --- | --- |
| `__global__ void k_x(...)`, `XY` macro (x, y, i, bounds check) | `kernel void k_x(..., uint2 gid [[thread_position_in_grid]])`, same bounds check |
| `LAUNCH(k, w, h, z, ...)` (32x8 blocks, z planes) | `dispatchThreads:MTLSizeMake(w, h, z) threadsPerThreadgroup:(32, 8, 1)` (non-uniform grids are fine on Apple GPUs) |
| `D` (device float planes) | `MTLBuffer`, `MTLResourceStorageModeShared` (unified memory: the CPU reads and writes it directly) |
| `cudaMallocAsync` / `cudaFreeAsync` | a buffer pool: reuse freed buffers by size (making MTLBuffers per step is slow) |
| `upload` / pinned staging / `cudaMemcpyAsync` | copy rows straight into a shared buffer (no staging: unified memory); `k_unpack` as in CUDA |
| `download` + `cudaStreamSynchronize` | commit the command buffer, `waitUntilCompleted`, read the shared buffer |
| one stream `S` | one `MTLCommandQueue`; encode many kernels into one command buffer between host reads |
| `erff` | **not in Metal**: write one (e.g. a port of a single-precision erf such as fdlibm's `erff`); test it against `std::erf` on the host over [-6, 6] |
| `__half2float(__ushort_as_half(u))` | `float(as_type<half>(ushort(u)))` |
| `fminf / fmaxf` (NaN-safe clamps) | `fmin / fmax` (also return the non-NaN operand) |
| `isfinite`, `isnan`, `copysignf`, `expf`, `floorf` | `isfinite`, `isnan`, `copysign`, `exp`, `floor` (precise math, see below) |

Precision: Metal compiles with **fast math on by default**, which changes results. Compile the kernels with
`-fno-fast-math` (offline compiler) and, if any are compiled at run time, `MTLCompileOptions.mathMode =
MTLMathModeSafe` (older: `fastMathEnabled = NO`). Metal has no `double`; nothing here needs it. Fused
multiply-add is fine (CUDA uses it too).

Statistics: as in CUDA, the noise statistics gather their sample pixels on the GPU (`k_gather`, `k_valid`) and
run the medians on the CPU (`profile_from_samples`, shared code); keep that split.

The frame cache (`keep frames on GPU`): same as CUDA (`FrameCache`: frames matched by `content_hash`, kept
in their upload format, those a render did not use dropped after it; on failure: drop everything, run again
without). With unified memory the gain is smaller than on a discrete GPU, but keep the behaviour the same.

### Checking the port

1. `python3 tools/check_ref.py --exe build/fd_cli` (GPU path) must PASS, tolerance 2e-5 (CUDA lands at ~5e-6).
   A kernel translated wrong usually shows as a large difference on some settings only: settings 3-7 use
   detail / sharpen / shadow lift, `mini_hard` the NaN / negative-black handling.
2. `python3 tools/check_ref.py --exe build/fd_cli --cpu` must still PASS (the CPU path untouched).
3. Run the timing (`FLOMFY_DENOISE_TIMING=1 build/fd_cli ...` on a 4K clip, or in Nuke) and report the stages.
4. In Nuke and Resolve: the node renders, `keep frames on GPU` on and off give the same picture, frames
   rendered after a change upstream update.

### Report to the owner

What was built and checked (with the `check_ref.py` result lines), timings CPU vs Metal at 4K, anything that
did not work. Then, when the owner agrees: commit on the `mac` branch, `sh tools/make_dist.sh`, commit
`dist/`, push, and open a pull request for the Linux side to review.
