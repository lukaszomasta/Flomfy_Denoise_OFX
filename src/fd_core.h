// Flomfy Denoise core: temporal (optical-flow aligned) + two-pass wavelet denoise.
// A C++ port of FlomfyComp Denoise (Flomfy_Compositing_Pack/flomfy_comp/denoise.py); keep the two in step.
// No dependencies beyond the C++17 standard library.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace fd {

// Planar float image: channel k, row y, column x at v[(k * h + y) * w + x]. Row 0 is the top row.
struct Img {
    int w = 0, h = 0, c = 0;
    std::vector<float> v;
    Img() = default;
    Img(int w_, int h_, int c_, float fill = 0.f) : w(w_), h(h_), c(c_), v(size_t(w_) * h_ * c_, fill) {}
    float* ch(int k) { return v.data() + size_t(k) * w * h; }
    const float* ch(int k) const { return v.data() + size_t(k) * w * h; }
    size_t plane() const { return size_t(w) * h; }
};

struct Params {
    float amount = 1.f;          // spatial filtering: 1 = what the measured noise calls for
    float chroma = 1.5f;         // colour differences filtered this much harder
    int frames = 7;              // frames either side averaged (0: neighbours only measure the noise)
    float motion_tolerance = 1.f;
    float shadow_lift = 0.f;
    float detail = 0.f;          // give back removed detail that is surely picture (0..1)
    float sharpen = 0.f;         // noise-aware sharpening of brightness (0..2)
    float sharpen_size = 1.f;    // pixels
    float halo = 0.1f;           // how far sharpened edges may pass their neighbourhood's range
};

// U15: After Effects' 16 bits a channel, 0..32768 (the others: 0..255, 0..65535, half and float as they are)
enum class Depth { U8, U16, Half, Float, U15 };
inline int depth_bytes(Depth d) { return d == Depth::U8 ? 1 : (d == Depth::Float ? 4 : 2); }

// A picture as the caller holds it: interleaved pixels, `nc` values each (1 grey, 3 RGB, 4 RGBA: the three
// from `red` on are taken; After Effects' ARGB: nc 4, red 1), rows `row_bytes` apart in memory starting at `data`. bottom_up: the first stored row is
// the bottom of the picture (OpenFX). Nothing is copied: it must stay valid during denoise().
struct HostImage {
    const void* data = nullptr;
    std::ptrdiff_t row_bytes = 0;
    int w = 0, h = 0, nc = 0;
    int red = 0;  // where red is in a pixel (nc >= red + 3)
    Depth depth = Depth::Float;
    bool bottom_up = false;
    size_t pixel_bytes() const { return size_t(nc) * depth_bytes(depth); }
    // the stored row s (0: the first in memory)
    const unsigned char* stored_row(int s) const {
        return static_cast<const unsigned char*>(data) + std::ptrdiff_t(s) * row_bytes;
    }
    // the picture's row y, counted from the top
    const unsigned char* row(int y) const { return stored_row(bottom_up ? h - 1 - y : y); }
};

// A neighbouring frame: its offset from the frame being denoised (-3 .. +3 ...) and its picture (the same
// size as the reference).
struct Frame {
    int offset;
    HostImage img;
};

// Frames kept on the GPU between renders (one per plugin instance): a frame whose pixels hash the same as a
// kept one is not uploaded again. After each render only the frames that render used are kept.
class FrameCache;
std::shared_ptr<FrameCache> make_frame_cache();

// Denoise `ref` with the given neighbours (any order; those beyond params.frames, except +-1, are ignored).
// Returns the denoised RGB planes, top row first (before mix / mask, which the caller applies).
// `cancelled` is polled between steps; when it returns true the result is unspecified (may be empty).
// `cache`: optional, see FrameCache (the GPU path only).
Img denoise(const HostImage& ref, const std::vector<Frame>& neighbours, const Params& p,
            const std::function<bool()>& cancelled = nullptr, FrameCache* cache = nullptr);

// 64-bit hash of a picture's pixels (row padding left out) and of its size and format.
uint64_t content_hash(const HostImage& im);

// RGB planes of a host picture (grey repeated), top row first.
Img to_img(const HostImage& im);

// f(begin, end) over rows [0, rows) on the worker pool (the calling thread works too).
void parallel_rows(int rows, const std::function<void(int, int)>& f);

// The worker pool size (default: hardware threads). 0 = default.
void set_threads(int n);

}  // namespace fd
