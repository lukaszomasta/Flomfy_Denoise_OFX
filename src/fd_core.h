// Flomfy Denoise core: temporal (optical-flow aligned) + two-pass wavelet denoise.
// A C++ port of FlomfyComp Denoise (Flomfy_Compositing_Pack/flomfy_comp/denoise.py); keep the two in step.
// No dependencies beyond the C++17 standard library.
#pragma once

#include <functional>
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

// A neighbouring frame: its offset from the frame being denoised (-3 .. +3 ...) and its RGB (3 planes,
// same size as the reference).
struct Neighbour {
    int offset;
    const Img* rgb;
};

// Denoise `ref` (3 planes, RGB) with the given neighbours (any order; those beyond params.frames, except
// +-1, are ignored). Returns the denoised RGB (before mix / mask, which the caller applies).
// `cancelled` is polled between steps; when it returns true the result is unspecified.
Img denoise(const Img& ref, const std::vector<Neighbour>& neighbours, const Params& p,
            const std::function<bool()>& cancelled = nullptr);

// The worker pool size (default: hardware threads). 0 = default.
void set_threads(int n);

}  // namespace fd
