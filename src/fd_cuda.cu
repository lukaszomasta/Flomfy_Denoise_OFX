// Flomfy Denoise, CUDA path. The same steps as denoise_cpu (fd_core.cpp), kernel for kernel; the noise
// statistics (medians per brightness band) run on the host from downloaded planes, with the CPU code, so
// both paths measure alike. Frames are uploaded one at a time: GPU memory stays at a few frames.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <mutex>
#include <string>

#include "fd_internal.h"

namespace fd {
namespace {

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); \
    } while (0)

cudaStream_t S = nullptr;

// ------------------------------------------------------------------ device image

struct D {
    int w = 0, h = 0, c = 0;
    float* p = nullptr;
    D() = default;
    D(int w_, int h_, int c_) : w(w_), h(h_), c(c_) {
        CK(cudaMallocAsync(&p, bytes(), S));
    }
    D(const D&) = delete;
    D& operator=(const D&) = delete;
    D(D&& o) noexcept { *this = std::move(o); }
    D& operator=(D&& o) noexcept {
        if (this != &o) {
            release();
            w = o.w; h = o.h; c = o.c; p = o.p;
            o.p = nullptr;
        }
        return *this;
    }
    ~D() { release(); }
    void release() {
        if (p) cudaFreeAsync(p, S);
        p = nullptr;
    }
    size_t plane() const { return size_t(w) * h; }
    size_t bytes() const { return plane() * c * sizeof(float); }
};

D upload(const Img& img) {
    D d(img.w, img.h, img.c);
    CK(cudaMemcpyAsync(d.p, img.v.data(), d.bytes(), cudaMemcpyHostToDevice, S));
    return d;
}

Img download(const D& d) {
    Img img(d.w, d.h, d.c);
    CK(cudaMemcpyAsync(img.v.data(), d.p, d.bytes(), cudaMemcpyDeviceToHost, S));
    CK(cudaStreamSynchronize(S));
    return img;
}

dim3 grid(int w, int h, int z = 1) { return dim3((w + 31) / 32, (h + 7) / 8, z); }
const dim3 BLOCK(32, 8);
#define XY                                                         \
    const int x = blockIdx.x * blockDim.x + threadIdx.x;           \
    const int y = blockIdx.y * blockDim.y + threadIdx.y;           \
    if (x >= w || y >= h) return;                                  \
    const size_t i = size_t(y) * w + x;
#define LAUNCH(kernel, w, h, z, ...) kernel<<<grid(w, h, z), BLOCK, 0, S>>>(__VA_ARGS__)

__device__ __forceinline__ int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
__device__ __forceinline__ float clampf(float v, float lo, float hi) { return fminf(fmaxf(v, lo), hi); }

// ------------------------------------------------------------------ kernels: basic ops

__constant__ float OPPm[3][3] = {{0.57735026919f, 0.57735026919f, 0.57735026919f},
                                 {0.70710678119f, 0.f, -0.70710678119f},
                                 {0.40824829046f, -0.81649658093f, 0.40824829046f}};

__global__ void k_opp(const float* in, float* out, int w, int h, int inverse) {
    XY;
    const size_t pl = size_t(w) * h;
    float a = in[i], b = in[i + pl], c = in[i + 2 * pl];
    for (int k = 0; k < 3; ++k)
        out[i + k * pl] = inverse ? OPPm[0][k] * a + OPPm[1][k] * b + OPPm[2][k] * c
                                  : OPPm[k][0] * a + OPPm[k][1] * b + OPPm[k][2] * c;
}

__global__ void k_mean(const float* in, float* out, int w, int h, int c) {
    XY;
    const size_t pl = size_t(w) * h;
    float s = 0;
    for (int k = 0; k < c; ++k) s += in[i + k * pl];
    out[i] = s / c;
}

__global__ void k_box_h(const float* in, float* out, int w, int h, int r) {
    XY;
    const float* row = in + size_t(blockIdx.z) * w * h + size_t(y) * w;
    float s = 0;
    for (int d = -r; d <= r; ++d) s += row[clampi(x + d, 0, w - 1)];
    out[size_t(blockIdx.z) * w * h + i] = s / float(2 * r + 1);
}

__global__ void k_box_v(const float* in, float* out, int w, int h, int r) {
    XY;
    const float* pl = in + size_t(blockIdx.z) * w * h;
    float s = 0;
    for (int d = -r; d <= r; ++d) s += pl[size_t(clampi(y + d, 0, h - 1)) * w + x];
    out[size_t(blockIdx.z) * w * h + i] = s / float(2 * r + 1);
}

struct Kern {
    int r;
    float k[64];
};

__global__ void k_sep_h(const float* in, float* out, int w, int h, Kern K) {
    XY;
    const float* row = in + size_t(blockIdx.z) * w * h + size_t(y) * w;
    float s = 0;
    for (int d = -K.r; d <= K.r; ++d) s += K.k[d + K.r] * row[clampi(x + d, 0, w - 1)];
    out[size_t(blockIdx.z) * w * h + i] = s;
}

__global__ void k_sep_v(const float* in, float* out, int w, int h, Kern K) {
    XY;
    const float* pl = in + size_t(blockIdx.z) * w * h;
    float s = 0;
    for (int d = -K.r; d <= K.r; ++d) s += K.k[d + K.r] * pl[size_t(clampi(y + d, 0, h - 1)) * w + x];
    out[size_t(blockIdx.z) * w * h + i] = s;
}

__global__ void k_avgpool(const float* in, float* out, int win, int hin, int w, int h, int s) {
    XY;
    const float* pl = in + size_t(blockIdx.z) * win * hin;
    float acc = 0;
    for (int j = 0; j < s; ++j)
        for (int q = 0; q < s; ++q) acc += pl[size_t(y * s + j) * win + x * s + q];
    out[size_t(blockIdx.z) * w * h + i] = acc / float(s * s);
}

__global__ void k_resize(const float* in, float* out, int win, int hin, int w, int h, float mul) {
    XY;
    const float* pl = in + size_t(blockIdx.z) * win * hin;
    float sx = fmaxf(0.f, (x + 0.5f) * (float(win) / w) - 0.5f);
    float sy = fmaxf(0.f, (y + 0.5f) * (float(hin) / h) - 0.5f);
    int x0 = min(int(sx), win - 1), y0 = min(int(sy), hin - 1);
    int x1 = min(x0 + 1, win - 1), y1 = min(y0 + 1, hin - 1);
    float lx = sx - x0, ly = sy - y0;
    float a = pl[size_t(y0) * win + x0] * (1 - lx) + pl[size_t(y0) * win + x1] * lx;
    float b = pl[size_t(y1) * win + x0] * (1 - lx) + pl[size_t(y1) * win + x1] * lx;
    out[size_t(blockIdx.z) * w * h + i] = (a * (1 - ly) + b * ly) * mul;
}

__device__ __forceinline__ float sample_border(const float* p, int w, int h, float sx, float sy) {
    sx = clampf(sx, 0.f, float(w - 1));
    sy = clampf(sy, 0.f, float(h - 1));
    int x0 = int(sx), y0 = int(sy);
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float fx = sx - x0, fy = sy - y0;
    const float* r0 = p + size_t(y0) * w;
    const float* r1 = p + size_t(y1) * w;
    return (r0[x0] * (1 - fx) + r0[x1] * fx) * (1 - fy) + (r1[x0] * (1 - fx) + r1[x1] * fx) * fy;
}

__global__ void k_warp(const float* img, const float* flow, float* out, float* inside, int w, int h, int c) {
    XY;
    const size_t pl = size_t(w) * h;
    float sx = x + flow[i], sy = y + flow[i + pl];
    for (int k = 0; k < c; ++k) out[i + k * pl] = sample_border(img + k * pl, w, h, sx, sy);
    if (inside) inside[i] = (sx >= -0.5f && sx <= w - 0.5f && sy >= -0.5f && sy <= h - 0.5f) ? 1.f : 0.f;
}

// central differences, end columns / rows repeating their neighbour
__device__ __forceinline__ float gx_at(const float* p, int w, int x, int y) {
    if (w < 3) return 0.f;
    int xx = clampi(x, 1, w - 2);
    return 0.5f * (p[size_t(y) * w + xx + 1] - p[size_t(y) * w + xx - 1]);
}
__device__ __forceinline__ float gy_at(const float* p, int w, int h, int x, int y) {
    if (h < 3) return 0.f;
    int yy = clampi(y, 1, h - 2);
    return 0.5f * (p[size_t(yy + 1) * w + x] - p[size_t(yy - 1) * w + x]);
}

__global__ void k_lk_prod(const float* i0, const float* i1w, float* prod, int w, int h) {
    XY;
    const size_t pl = size_t(w) * h;
    float gx = 0.5f * (gx_at(i1w, w, x, y) + gx_at(i0, w, x, y));
    float gy = 0.5f * (gy_at(i1w, w, h, x, y) + gy_at(i0, w, h, x, y));
    float t = i1w[i] - i0[i];
    prod[i] = gx * gx;
    prod[i + pl] = gx * gy;
    prod[i + 2 * pl] = gy * gy;
    prod[i + 3 * pl] = gx * t;
    prod[i + 4 * pl] = gy * t;
}

__global__ void k_lk_solve(const float* Sm, const float* flow, float* weighted, int w, int h) {
    XY;
    const size_t pl = size_t(w) * h;
    float a11 = Sm[i] + 1e-4f, a12 = Sm[i + pl], a22 = Sm[i + 2 * pl] + 1e-4f;
    float b1 = Sm[i + 3 * pl], b2 = Sm[i + 4 * pl];
    float det = a11 * a22 - a12 * a12;
    float du = clampf(-(a22 * b1 - a12 * b2) / det, -2.f, 2.f);
    float dv = clampf(-(a11 * b2 - a12 * b1) / det, -2.f, 2.f);
    float c = fmaxf(0.f, det / (a11 + a22));
    weighted[i] = (flow[i] + du) * c;
    weighted[i + pl] = (flow[i + pl] + dv) * c;
    weighted[i + 2 * pl] = c;  // the confidence rides along as a third channel
}

__global__ void k_lk_norm(const float* wb, float* flow, int w, int h) {
    XY;
    const size_t pl = size_t(w) * h;
    float c = fmaxf(wb[i + 2 * pl], 1e-12f);
    flow[i] = wb[i] / c;
    flow[i + pl] = wb[i + pl] / c;
}

__global__ void k_flowluma(const float* rgb, float* out, int w, int h, float lo, float range) {
    XY;
    const size_t pl = size_t(w) * h;
    float v = (rgb[i] + rgb[i + pl] + rgb[i + 2 * pl]) / 3.f;
    out[i] = powf(clampf((v - lo) / range, 0.f, 1.f), 1.f / 2.2f);
}

__global__ void k_diff2(const float* a, const float* b, float* out, int w, int h) {
    XY;
    const size_t o = size_t(blockIdx.z) * w * h + i;
    float d = a[o] - b[o];
    out[o] = d * d;
}

__global__ void k_sub(const float* a, const float* b, float* out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}
__global__ void k_sq(const float* a, float* out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * a[i];
}
__global__ void k_add(float* a, const float* b, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}
__global__ void k_fill(float* a, float v, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] = v;
}
#define LAUNCH1D(kernel, n, ...) kernel<<<unsigned((n + 255) / 256), 256, 0, S>>>(__VA_ARGS__, n)

// ------------------------------------------------------------------ per-pixel profiles

struct Prof {
    float centres[BANDS];
    float p[BANDS * 3];
    int C;
};

__device__ __forceinline__ float prof_at(const Prof& P, float L, int k) {
    float x = clampf(L, P.centres[0], P.centres[BANDS - 1]);
    int hi = 0;
    while (hi < BANDS && P.centres[hi] < x) ++hi;  // lower_bound
    hi = clampi(hi, 1, BANDS - 1);
    int lo = hi - 1;
    float t = (x - P.centres[lo]) / fmaxf(P.centres[hi] - P.centres[lo], 1e-9f);
    return P.p[lo * P.C + k] * (1 - t) + P.p[hi * P.C + k] * t;
}

Prof make_prof(const std::vector<float>& prof, int C, const Bands& b) {
    Prof P;
    for (int k = 0; k < BANDS; ++k) P.centres[k] = b.centres[k];
    for (size_t k = 0; k < prof.size() && k < size_t(BANDS * 3); ++k) P.p[k] = prof[k];
    P.C = C;
    return P;
}

__global__ void k_per_pixel(const float* luma, float* out, int w, int h, Prof P) {
    XY;
    for (int k = 0; k < P.C; ++k) out[i + size_t(k) * w * h] = prof_at(P, luma[i], k);
}

// ------------------------------------------------------------------ temporal accumulation

__global__ void k_temporal(const float* ref, const float* wj, const float* inside, const float* d2,
                           const float* match, float* acc, float* wsum, float* wsq, float* noise, float* nerr,
                           int w, int h, int average, int nearest, int first, float tol) {
    XY;
    const size_t pl = size_t(w) * h;
    float err = (d2[i] / match[i] + d2[i + pl] / match[i + pl] + d2[i + 2 * pl] / match[i + 2 * pl]) / 3.f;
    if (average) {
        float ex = fmaxf(err - 1.f, 0.f) / (0.5f * tol);
        float wt = expf(-ex * ex) * inside[i];
        for (int k = 0; k < 3; ++k) acc[i + k * pl] += wj[i + k * pl] * wt;
        wsum[i] += wt;
        wsq[i] += wt * wt;
    }
    if (nearest) {
        float ee = inside[i] > 0 ? err : INFINITY;
        if (first || ee < nerr[i]) {
            for (int k = 0; k < 3; ++k) noise[i + k * pl] = (ref[i + k * pl] - wj[i + k * pl]) * 0.70710678118f;
            nerr[i] = ee;
        }
    }
}

__global__ void k_finalize(const float* acc, const float* wsum, const float* wsq, float* fused, float* neff,
                           int w, int h) {
    XY;
    const size_t pl = size_t(w) * h;
    float s = wsum[i];
    for (int k = 0; k < 3; ++k) fused[i + k * pl] = acc[i + k * pl] / s;
    neff[i] = s * s / wsq[i];
}

// ------------------------------------------------------------------ wavelet

__constant__ float B3[5] = {1 / 16.f, 4 / 16.f, 6 / 16.f, 4 / 16.f, 1 / 16.f};

__device__ __forceinline__ int refl(int i, int n, int reflect) {
    if (reflect) {
        if (i < 0) return -i;
        if (i >= n) return 2 * (n - 1) - i;
        return i;
    }
    return clampi(i, 0, n - 1);
}

__global__ void k_atrous_v(const float* in, float* out, int w, int h, int step, int reflect) {
    XY;
    const float* pl = in + size_t(blockIdx.z) * w * h;
    float s = 0;
    for (int j = 0; j < 5; ++j) s += B3[j] * pl[size_t(refl(y + (j - 2) * step, h, reflect)) * w + x];
    out[size_t(blockIdx.z) * w * h + i] = s;
}

__global__ void k_atrous_h(const float* in, float* out, int w, int h, int step, int reflect) {
    XY;
    const float* row = in + size_t(blockIdx.z) * w * h + size_t(y) * w;
    float s = 0;
    for (int j = 0; j < 5; ++j) s += B3[j] * row[refl(x + (j - 2) * step, w, reflect)];
    out[size_t(blockIdx.z) * w * h + i] = s;
}

__global__ void k_keep(const float* detail, const float* energy, const float* luma, const float* left,
                       float* result, int w, int h, Prof P, float g0, float g1, float g2, int pilot) {
    XY;
    const size_t pl = size_t(w) * h;
    const float l = left ? left[i] : 1.f;
    const float gains[3] = {g0, g1, g2};
    for (int k = 0; k < 3; ++k) {
        float s = prof_at(P, luma[i], k) * l * gains[k];
        float np = s * s, en = fmaxf(energy[i + k * pl], 0.f);
        float keep = pilot ? en / fmaxf(en + np, 1e-20f) : clampf((en - np) / fmaxf(en, 1e-20f), 0.f, 1.f);
        result[i + k * pl] += detail[i + k * pl] * keep;
    }
}

__global__ void k_left(const float* neff, float* left, int w, int h) {
    XY;
    left[i] = rsqrtf(fmaxf(neff[i], 1.f));
}

__global__ void k_sigma(const float* match, float* sigma, int w, int h) {
    XY;
    for (int k = 0; k < 3; ++k) {
        size_t o = i + size_t(k) * w * h;
        sigma[o] = sqrtf(match[o] / 2.f);
    }
}

__global__ void k_clampmin(float* a, int w, int h, float lo) {
    XY;
    for (int k = 0; k < 3; ++k) {
        size_t o = i + size_t(k) * w * h;
        a[o] = fmaxf(a[o], lo);
    }
}

__global__ void k_unclip(float* v, const float* sigma, int w, int h, float strength) {
    XY;
    for (int k = 0; k < 3; ++k) {
        size_t o = i + size_t(k) * w * h;
        float s = fmaxf(sigma[o], 1e-6f), val = v[o], m = val;
        for (int it = 0; it < 8; ++it) {
            float z = m / s;
            float Phi = 0.5f * (1 + erff(z / 1.41421356f));
            float phi = expf(-0.5f * z * z) * 0.3989422804f;
            m -= (m * Phi + s * phi - val) / fmaxf(Phi, 1e-3f);
        }
        m = fminf(m, val);
        v[o] = val + (m - val) * strength;
    }
}

// ------------------------------------------------------------------ cubic warp, detail recovery, sharpening

__device__ __forceinline__ void cubic_w(float t, float w[4]) {
    const float a = CUBIC_A;
    auto nr = [a](float x) { return ((a + 2) * x - (a + 3)) * x * x + 1; };
    auto fr = [a](float x) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; };
    w[0] = fr(t + 1); w[1] = nr(t); w[2] = nr(1 - t); w[3] = fr(2 - t);
}

__global__ void k_warp_cubic(const float* img, const float* flow, float* out, float* inside, int w, int h, int c) {
    XY;
    const size_t pl = size_t(w) * h;
    float sx = x + flow[i], sy = y + flow[i + pl];
    float cx = clampf(sx, 0.f, float(w - 1)), cy = clampf(sy, 0.f, float(h - 1));
    float x0f = floorf(cx), y0f = floorf(cy);
    float wx[4], wy[4];
    cubic_w(cx - x0f, wx);
    cubic_w(cy - y0f, wy);
    int x0 = int(x0f), y0 = int(y0f), xs[4];
    for (int t = 0; t < 4; ++t) xs[t] = clampi(x0 + t - 1, 0, w - 1);
    for (int k = 0; k < c; ++k) {
        const float* p = img + k * pl;
        float acc = 0;
        for (int j = 0; j < 4; ++j) {
            const float* row = p + size_t(clampi(y0 + j - 1, 0, h - 1)) * w;
            float r = 0;
            for (int t = 0; t < 4; ++t) r += row[xs[t]] * wx[t];
            acc += r * wy[j];
        }
        out[i + k * pl] = acc;
    }
    if (inside) inside[i] = (sx >= -0.5f && sx <= w - 0.5f && sy >= -0.5f && sy <= h - 0.5f) ? 1.f : 0.f;
}

// opponent brightness of rgb into plane `k` of out
__global__ void k_bright(const float* rgb, float* out, int w, int h) {
    XY;
    const size_t pl = size_t(w) * h;
    out[i] = OPPm[0][0] * rgb[i] + OPPm[0][1] * rgb[i + pl] + OPPm[0][2] * rgb[i + 2 * pl];
}

// structure tensor products of d (one plane)
__global__ void k_cohprod(const float* d, float* J, int w, int h) {
    XY;
    const size_t pl = size_t(w) * h;
    float gx = gx_at(d, w, x, y), gy = gy_at(d, w, h, x, y);
    J[i] = gx * gx;
    J[i + pl] = gx * gy;
    J[i + 2 * pl] = gy * gy;
}

// sum over frame pairs of their detail products where both have the pixel, and how many pairs do
__global__ void k_pairs(const float* od, const float* seen, float* out, int w, int h, int K) {
    XY;
    const size_t pl = size_t(w) * h;
    float p = 0, q = 0;
    for (int a = 0; a < K; ++a)
        for (int b = a + 1; b < K; ++b) {
            float s2 = seen[i + a * pl] * seen[i + b * pl];
            p += od[i + a * pl] * od[i + b * pl] * s2;
            q += s2;
        }
    out[i] = p;
    out[i + pl] = q;
}

// final pass with the look: as k_keep (pilot), then recovery / sharpening of channel 0
__global__ void k_keep_look(const float* detail, const float* energy, const float* luma, const float* left,
                            const float* fe, const float* J, const float* P, float* result, float* plain, int w,
                            int h, Prof Pr, float g0, float g1, float g2, float det, float sharpen, float sw) {
    XY;
    const size_t pl = size_t(w) * h;
    const float l = left ? left[i] : 1.f;
    const float gains[3] = {g0, g1, g2};
    float keeps[3];
    for (int k = 0; k < 3; ++k) {
        float s = prof_at(Pr, luma[i], k) * l * gains[k];
        float np = s * s, en = fmaxf(energy[i + k * pl], 0.f);
        keeps[k] = en / fmaxf(en + np, 1e-20f);
    }
    const float s0 = prof_at(Pr, luma[i], 0), ln = s0 * l, np0 = (ln * g0) * (ln * g0);
    float k0 = keeps[0];
    if (det > 0) {
        float f = fmaxf(fe[i], 0.f);
        float stands = clampf((f - np0) / fmaxf(f, 1e-20f), 0.f, 1.f);
        float a = J[i], b = J[i + pl], c = J[i + 2 * pl];
        float coh = clampf(((a - c) * (a - c) + 4 * b * b) / fmaxf((a + c) * (a + c), 1e-30f), 0.f, 1.f);
        float sure = clampf((coh - COH_LO) / (COH_HI - COH_LO), 0.f, 1.f) * stands;
        if (P) {
            float pw = P[i + pl];
            float picture = pw > 0.25f ? P[i] / fmaxf(pw, 1e-3f) : 0.f;
            float held = fmaxf(picture - AGREE_FLOOR * s0 * s0, 0.f);
            sure = fmaxf(sure, held / fmaxf(held + np0, 1e-20f));
        }
        k0 += det * sure * (1 - k0);
    }
    if (plain) plain[i] += detail[i] * k0;
    if (sharpen > 0 && sw > 0.01f) {
        float pe = fmaxf(energy[i], 0.f);
        float snr = pe / fmaxf(pe + SHARPEN_SNR * ln * ln, 1e-20f);
        k0 *= 1 + sharpen * sw * snr;
    }
    keeps[0] = k0;
    for (int k = 0; k < 3; ++k) result[i + k * pl] += detail[i + k * pl] * keeps[k];
}

__global__ void k_minmax_h(const float* in, float* out, int w, int h, int r, int mx) {
    XY;
    const float* row = in + size_t(y) * w;
    float m = row[x];
    for (int d = -r; d <= r; ++d) {
        float v = row[clampi(x + d, 0, w - 1)];
        m = mx ? fmaxf(m, v) : fminf(m, v);
    }
    out[i] = m;
}

__global__ void k_minmax_v(const float* in, float* out, int w, int h, int r, int mx) {
    XY;
    float m = in[i];
    for (int d = -r; d <= r; ++d) {
        float v = in[size_t(clampi(y + d, 0, h - 1)) * w + x];
        m = mx ? fmaxf(m, v) : fminf(m, v);
    }
    out[i] = m;
}

__global__ void k_halo(float* v, const float* hi, const float* lo, int w, int h, float halo) {
    XY;
    float room = (hi[i] - lo[i]) * halo;
    v[i] = fminf(fmaxf(v[i], lo[i] - room), hi[i] + room);
}

// ------------------------------------------------------------------ host wrappers

D box(const D& t, int r) {
    D tmp(t.w, t.h, t.c), out(t.w, t.h, t.c);
    LAUNCH(k_box_h, t.w, t.h, t.c, t.p, tmp.p, t.w, t.h, r);
    LAUNCH(k_box_v, t.w, t.h, t.c, tmp.p, out.p, t.w, t.h, r);
    return out;
}

Kern kern(const std::vector<float>& k) {
    Kern K;
    K.r = int(k.size() - 1) / 2;
    if (k.size() > 64) throw std::runtime_error("kernel too wide");
    for (size_t i = 0; i < k.size(); ++i) K.k[i] = k[i];
    return K;
}

D sep_blur(const D& t, const Kern& K) {
    D tmp(t.w, t.h, t.c), out(t.w, t.h, t.c);
    LAUNCH(k_sep_h, t.w, t.h, t.c, t.p, tmp.p, t.w, t.h, K);
    LAUNCH(k_sep_v, t.w, t.h, t.c, tmp.p, out.p, t.w, t.h, K);
    return out;
}

D avg_pool(const D& t, int s) {
    D out(t.w / s, t.h / s, t.c);
    LAUNCH(k_avgpool, out.w, out.h, t.c, t.p, out.p, t.w, t.h, out.w, out.h, s);
    return out;
}

D resize(const D& t, int w, int h, float mul) {
    D out(w, h, t.c);
    LAUNCH(k_resize, w, h, t.c, t.p, out.p, t.w, t.h, w, h, mul);
    return out;
}

D warp(const D& img, const D& flow, D* inside) {
    D out(img.w, img.h, img.c);
    if (inside) *inside = D(img.w, img.h, 1);
    LAUNCH(k_warp, img.w, img.h, 1, img.p, flow.p, out.p, inside ? inside->p : nullptr, img.w, img.h, img.c);
    return out;
}

D warp_cubic(const D& img, const D& flow, D* inside) {
    D out(img.w, img.h, img.c);
    if (inside) *inside = D(img.w, img.h, 1);
    LAUNCH(k_warp_cubic, img.w, img.h, 1, img.p, flow.p, out.p, inside ? inside->p : nullptr, img.w, img.h, img.c);
    return out;
}

D mean(const D& t) {
    D out(t.w, t.h, 1);
    LAUNCH(k_mean, t.w, t.h, 1, t.p, out.p, t.w, t.h, t.c);
    return out;
}

D opp(const D& t, bool inverse) {
    D out(t.w, t.h, 3);
    LAUNCH(k_opp, t.w, t.h, 1, t.p, out.p, t.w, t.h, inverse ? 1 : 0);
    return out;
}

D sub(const D& a, const D& b) {
    D out(a.w, a.h, a.c);
    size_t n = a.plane() * a.c;
    LAUNCH1D(k_sub, n, a.p, b.p, out.p);
    return out;
}

D sq(const D& a) {
    D out(a.w, a.h, a.c);
    size_t n = a.plane() * a.c;
    LAUNCH1D(k_sq, n, a.p, out.p);
    return out;
}

D filled(int w, int h, int c, float v) {
    D out(w, h, c);
    size_t n = out.plane() * c;
    LAUNCH1D(k_fill, n, out.p, v);
    return out;
}

D copy(const D& a) {
    D out(a.w, a.h, a.c);
    CK(cudaMemcpyAsync(out.p, a.p, a.bytes(), cudaMemcpyDeviceToDevice, S));
    return out;
}

D atrous(const D& t, int level) {
    const int step = 1 << level, pad = 2 * step;
    const int reflect = std::min(t.w, t.h) > pad ? 1 : 0;
    D tmp(t.w, t.h, t.c), out(t.w, t.h, t.c);
    LAUNCH(k_atrous_v, t.w, t.h, t.c, t.p, tmp.p, t.w, t.h, step, reflect);
    LAUNCH(k_atrous_h, t.w, t.h, t.c, tmp.p, out.p, t.w, t.h, step, reflect);
    return out;
}

// ---- optical flow: the reference's pyramid is built once and reused for every neighbour

struct Pyramid {
    std::vector<D> levels;
};

Pyramid pyramid(D level0) {
    static const Kern k1 = kern(gauss(1.f));
    Pyramid P;
    P.levels.push_back(std::move(level0));
    while (std::min(P.levels.back().w, P.levels.back().h) > 48)
        P.levels.push_back(avg_pool(sep_blur(P.levels.back(), k1), 2));
    return P;
}

D lk_flow(const Pyramid& pa, const Pyramid& pb) {
    static const Kern kw = kern(gauss(FLOW_WINDOW)), ks = kern(gauss(FLOW_SMOOTH));
    D flow = filled(pa.levels.back().w, pa.levels.back().h, 2, 0.f);
    for (int level = int(pa.levels.size()) - 1; level >= 0; --level) {
        const D& i0 = pa.levels[level];
        const D& i1 = pb.levels[level];
        const int w = i0.w, h = i0.h;
        if (flow.w != w || flow.h != h) flow = resize(flow, w, h, 2.f);
        D prod(w, h, 5), weighted(w, h, 3);
        for (int it = 0; it < FLOW_ITERS; ++it) {
            D i1w = warp(i1, flow, nullptr);
            LAUNCH(k_lk_prod, w, h, 1, i0.p, i1w.p, prod.p, w, h);
            D Sm = sep_blur(prod, kw);
            LAUNCH(k_lk_solve, w, h, 1, Sm.p, flow.p, weighted.p, w, h);
            D wb = sep_blur(weighted, ks);
            LAUNCH(k_lk_norm, w, h, 1, wb.p, flow.p, w, h);
        }
    }
    return flow;
}

D flow_luma(const D& rgb, const FlowLuma& f) {
    D y(rgb.w, rgb.h, 1);
    LAUNCH(k_flowluma, rgb.w, rgb.h, 1, rgb.p, y.p, rgb.w, rgb.h, f.lo, std::max(f.hi - f.lo, 1e-6f));
    return f.scale > 1 ? avg_pool(y, f.scale) : std::move(y);
}

D full_flow(const Pyramid& pref, const D& other_rgb, const FlowLuma& f, int w, int h) {
    Pyramid po = pyramid(flow_luma(other_rgb, f));
    D fl = lk_flow(pref, po);
    if (f.scale > 1) fl = resize(fl, w, h, float(f.scale));
    return fl;
}

// ---- spatial

struct Look {
    float detail = 0, sharpen = 0, size = 1;
    const D* obs = nullptr;   // K planes: raw frame's and nearest neighbours' brightness
    const D* seen = nullptr;  // K planes: 1 where that frame has the pixel
};

// final pass with detail recovery / sharpening; plain gets the unsharpened brightness when sharpening
D wavelet_look(const D& o, const D& pilot, const D& luma, const std::vector<Prof>& profs, const float g[3],
               const D* left, const Look& look, D* plain) {
    const int w = o.w, h = o.h;
    D cur = copy(o), pcur = copy(pilot), obs;
    if (look.obs) obs = copy(*look.obs);
    D result = filled(w, h, 3, 0.f);
    const bool sharpening = look.sharpen > 0;
    if (sharpening) *plain = filled(w, h, 1, 0.f);
    for (int level = 0; level < SCALES; ++level) {
        D smooth = atrous(cur, level);
        D detail = sub(cur, smooth);
        D psmooth = atrous(pcur, level);
        D energy = box(sq(sub(pcur, psmooth)), 1);
        pcur = std::move(psmooth);
        D fe, J, P;
        if (look.detail > 0) {
            fe = box(sq(detail), 1);  // channel 0 used
            D Jr(w, h, 3);
            LAUNCH(k_cohprod, w, h, 1, detail.p, Jr.p, w, h);
            const Kern kl = kern(gauss(1.5f * float(1 << level)));
            J = sep_blur(Jr, kl);
            if (obs.p) {
                D osmooth = atrous(obs, level);
                D od = sub(obs, osmooth);
                obs = std::move(osmooth);
                D pr(w, h, 2);
                LAUNCH(k_pairs, w, h, 1, od.p, look.seen->p, pr.p, w, h, od.c);
                P = sep_blur(pr, kl);
            }
        }
        LAUNCH(k_keep_look, w, h, 1, detail.p, energy.p, luma.p, left ? left->p : nullptr, fe.p, J.p, P.p,
               result.p, sharpening ? plain->p : nullptr, w, h, profs[level], g[0], g[1], g[2], look.detail,
               look.sharpen, sharpen_weight(look.size, level));
        cur = std::move(smooth);
    }
    size_t n = result.plane() * 3;
    LAUNCH1D(k_add, n, result.p, cur.p);
    if (sharpening) {
        size_t n1 = plain->plane();
        LAUNCH1D(k_add, n1, plain->p, cur.p);
    }
    return result;
}

void limit_halos(D& o, const D& plain, float halo, float size) {
    const int w = o.w, h = o.h, r = halo_radius(size);
    D t(w, h, 1), hi(w, h, 1), lo(w, h, 1);
    LAUNCH(k_minmax_h, w, h, 1, plain.p, t.p, w, h, r, 1);
    LAUNCH(k_minmax_v, w, h, 1, t.p, hi.p, w, h, r, 1);
    LAUNCH(k_minmax_h, w, h, 1, plain.p, t.p, w, h, r, 0);
    LAUNCH(k_minmax_v, w, h, 1, t.p, lo.p, w, h, r, 0);
    LAUNCH(k_halo, w, h, 1, o.p, hi.p, lo.p, w, h, halo);
}

D wavelet_pass(const D& o, const D* pilot, const D& luma, const std::vector<Prof>& profs, const float g[3],
               const D* left) {
    D cur = copy(o), pcur;
    if (pilot) pcur = copy(*pilot);
    D result = filled(o.w, o.h, 3, 0.f);
    for (int level = 0; level < SCALES; ++level) {
        D smooth = atrous(cur, level);
        D detail = sub(cur, smooth);
        D energy;
        if (pilot) {
            D psmooth = atrous(pcur, level);
            energy = box(sq(sub(pcur, psmooth)), 1);
            pcur = std::move(psmooth);
        } else {
            energy = box(sq(detail), 1);
        }
        LAUNCH(k_keep, o.w, o.h, 1, detail.p, energy.p, luma.p, left ? left->p : nullptr, result.p, o.w, o.h,
               profs[level], g[0], g[1], g[2], pilot ? 1 : 0);
        cur = std::move(smooth);
    }
    size_t n = result.plane() * 3;
    LAUNCH1D(k_add, n, result.p, cur.p);
    return result;
}

}  // namespace

bool cuda_available(std::string* err) {
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n == 0) {
        if (err) *err = e != cudaSuccess ? cudaGetErrorString(e) : "no CUDA device";
        return false;
    }
    return true;
}

bool denoise_cuda(const Img& ref_h, const std::vector<Neighbour>& nb_in, const Params& p,
                  const std::function<bool()>& cancelled, Img& out, std::string* err) {
    if (!cuda_available(err)) return false;
    const char* dev = std::getenv("FLOMFY_DENOISE_GPU");
    static std::mutex gpu_mutex;  // one denoise at a time on the GPU (instances render in parallel)
    std::lock_guard<std::mutex> lock(gpu_mutex);
    try {
        CK(cudaSetDevice(dev ? std::atoi(dev) : 0));
        if (!S) CK(cudaStreamCreateWithFlags(&S, cudaStreamNonBlocking));
        const int w = ref_h.w, h = ref_h.h;
        const int n_side = std::max(0, p.frames);
        D ref = upload(ref_h);
        D luma = mean(ref);
        Img luma_h = download(luma);
        Bands bands = band_edges(luma_h);

        // neighbours in denoise.py's order: -1, +1, -2, +2 ...
        std::vector<Neighbour> nb;
        const int reach = std::max(n_side, 1);
        for (int d = 1; d <= reach; ++d)
            for (int sgn : {-1, 1})
                for (const auto& n : nb_in)
                    if (n.offset == sgn * d && n.rgb && n.rgb->w == w && n.rgb->h == h) { nb.push_back(n); break; }

        D fused, neff, sigma, noise, obs, seen;  // obs / seen: for detail recovery
        std::vector<uint8_t> valid;
        bool has_noise = false;
        if (nb.empty()) {
            fused = copy(ref);
            neff = filled(w, h, 1, 1.f);
        } else {
            FlowLuma fs = flow_setup(ref_h);
            Pyramid pref = pyramid(flow_luma(ref, fs));
            struct Kept { int off; D wj, inside, d2; };
            auto prepare = [&](const Neighbour& n) {
                Kept k;
                k.off = n.offset;
                D rgb = upload(*n.rgb);
                D fl = full_flow(pref, rgb, fs, w, h);
                k.wj = warp_cubic(rgb, fl, &k.inside);
                D d2(w, h, 3);
                LAUNCH(k_diff2, w, h, 3, k.wj.p, ref.p, d2.p, w, h);
                k.d2 = box(d2, MATCH_BOX);
                return k;
            };
            // the nearest neighbours first: they measure what a match looks like
            std::vector<Kept> nearest;
            for (const auto& n : nb)
                if (std::abs(n.offset) == 1) nearest.push_back(prepare(n));
            std::vector<float> match;
            for (const auto& k : nearest) {
                auto pr = band_profile(download(k.d2), luma_h, bands, MEDIAN);
                if (match.empty()) match = pr;
                else for (size_t i = 0; i < pr.size(); ++i) match[i] = std::min(match[i], pr[i]);
            }
            Kept far_first;
            bool used_far_first = false;
            if (match.empty()) {  // no +-1 neighbour: the closest one measures
                far_first = prepare(nb[0]);
                match = band_profile(download(far_first.d2), luma_h, bands, MEDIAN);
                used_far_first = true;
            }
            D match_px(w, h, 3);
            LAUNCH(k_per_pixel, w, h, 1, luma.p, match_px.p, w, h, make_prof(match, 3, bands));
            LAUNCH(k_clampmin, w, h, 1, match_px.p, w, h, 1e-12f);
            sigma = D(w, h, 3);
            LAUNCH(k_sigma, w, h, 1, match_px.p, sigma.p, w, h);

            D acc = copy(ref), wsum = filled(w, h, 1, 1.f), wsq = filled(w, h, 1, 1.f);
            noise = D(w, h, 3);
            D nerr = filled(w, h, 1, INFINITY);
            bool have_noise = false;
            const float tol = std::max(p.motion_tolerance, 1e-3f);
            auto accumulate = [&](const Kept& k) {
                const int average = std::abs(k.off) <= n_side, near = std::abs(k.off) == 1;
                LAUNCH(k_temporal, w, h, 1, ref.p, k.wj.p, k.inside.p, k.d2.p, match_px.p, acc.p, wsum.p, wsq.p,
                       noise.p, nerr.p, w, h, average, near, have_noise ? 0 : 1, tol);
                if (near) have_noise = true;
            };
            size_t ni = 0;
            for (const auto& n : nb) {
                if (cancelled && cancelled()) { out = ref_h; return true; }  // aborted: no CPU fallback
                if (std::abs(n.offset) == 1) {
                    accumulate(nearest[ni++]);
                } else if (used_far_first && n.offset == nb[0].offset) {
                    accumulate(far_first);
                } else {
                    if (std::abs(n.offset) > n_side) continue;  // only measured, and only +-1 measure
                    Kept k = prepare(n);
                    accumulate(k);
                }
            }
            if (p.detail > 0 && !nearest.empty()) {
                const int K = 1 + int(nearest.size());
                obs = D(w, h, K);
                seen = filled(w, h, K, 1.f);
                LAUNCH(k_bright, w, h, 1, ref.p, obs.p, w, h);
                for (int k = 1; k < K; ++k) {
                    LAUNCH(k_bright, w, h, 1, nearest[k - 1].wj.p, obs.p + obs.plane() * k, w, h);
                    CK(cudaMemcpyAsync(seen.p + seen.plane() * k, nearest[k - 1].inside.p, seen.plane() * sizeof(float),
                                       cudaMemcpyDeviceToDevice, S));
                }
            }
            nearest.clear();
            fused = D(w, h, 3);
            neff = D(w, h, 1);
            LAUNCH(k_finalize, w, h, 1, acc.p, wsum.p, wsq.p, fused.p, neff.p, w, h);
            if (have_noise) {
                Img nerr_h = download(nerr);
                valid.resize(size_t(w) * h);
                size_t good = 0;
                for (size_t i = 0; i < valid.size(); ++i) good += (valid[i] = nerr_h.v[i] < 1.3f);
                has_noise = double(good) / double(valid.size()) >= 0.05;
            }
        }

        // spatial, two passes
        D clean_opp;
        D fused_opp = opp(fused, false);
        if (p.amount <= 0 && p.sharpen <= 0) {
            clean_opp = std::move(fused_opp);
        } else {
            const float amount = std::max(p.amount, 0.f);
            const float g[3] = {amount, amount * p.chroma, amount * p.chroma};
            D left;
            if (has_noise) {
                left = D(w, h, 1);
                LAUNCH(k_left, w, h, 1, neff.p, left.p, w, h);
            }
            std::vector<Prof> profs;
            if (has_noise) {
                D ncur = opp(noise, false);
                for (int level = 0; level < SCALES; ++level) {
                    D ns = atrous(ncur, level);
                    profs.push_back(make_prof(band_profile(download(sub(ncur, ns)), luma_h, bands, MAD, &valid), 3, bands));
                    ncur = std::move(ns);
                }
            } else {
                D fine = sub(fused_opp, atrous(fused_opp, 0));
                auto low = band_profile(download(box(sq(fine), 1)), luma_h, bands, LOW);
                std::vector<float> white(low.size());
                for (size_t i = 0; i < low.size(); ++i) white[i] = std::sqrt(low[i] / QUIET_RATIO) / WHITE_SCALE[0];
                for (int level = 0; level < SCALES; ++level) {
                    std::vector<float> pr(white);
                    for (auto& x : pr) x *= WHITE_SCALE[level];
                    profs.push_back(make_prof(pr, 3, bands));
                }
            }
            D pilot = wavelet_pass(fused_opp, nullptr, luma, profs, g, has_noise ? &left : nullptr);
            if (p.detail <= 0 && p.sharpen <= 0) {
                clean_opp = wavelet_pass(fused_opp, &pilot, luma, profs, g, has_noise ? &left : nullptr);
            } else {
                Look look;
                look.detail = p.detail;
                look.sharpen = p.sharpen;
                look.size = p.sharpen_size;
                if (has_noise && obs.p) {
                    look.obs = &obs;
                    look.seen = &seen;
                }
                D plain;
                clean_opp = wavelet_look(fused_opp, pilot, luma, profs, g, has_noise ? &left : nullptr, look, &plain);
                if (p.sharpen > 0) limit_halos(clean_opp, plain, p.halo, p.sharpen_size);
            }
        }
        D clean = opp(clean_opp, true);
        if (p.shadow_lift > 0) {
            if (!sigma.p) {  // a single still: the finest scale's spread stands in for the raw noise
                auto prof = band_profile(download(sub(ref, box(ref, 1))), luma_h, bands, MAD);
                for (auto& x : prof) x *= 1.06f;
                sigma = D(w, h, 3);
                LAUNCH(k_per_pixel, w, h, 1, luma.p, sigma.p, w, h, make_prof(prof, 3, bands));
            }
            LAUNCH(k_unclip, w, h, 1, clean.p, sigma.p, w, h, p.shadow_lift);
        }
        CK(cudaGetLastError());
        out = download(clean);
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        cudaStreamSynchronize(S);
        return false;
    }
}

}  // namespace fd
