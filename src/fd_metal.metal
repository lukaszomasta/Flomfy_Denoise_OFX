// Flomfy Denoise, Metal kernels (macOS). A kernel-for-kernel port of fd_cuda.cu: keep the two in step.
// Built into the plugin as text and compiled when the GPU is first used, with fast math off (fd_metal.mm).
// fd_metal.mm puts the shared constants in front (BANDS, CUBIC_A, AGREE_FLOOR, COH_LO, COH_HI, SHARPEN_SNR,
// UNCLIP_FLOOR), from fd_internal.h.
//
// Arguments are bound in the order the CUDA kernels take them ([[buffer(n)]]); the 1D kernels get their
// element count last. Where CUDA passes a null pointer for an optional plane, a flag says whether it is there.

#include <metal_stdlib>
using namespace metal;

#define B(n) [[buffer(n)]]
#define GID uint3 gid [[thread_position_in_grid]]
#define XY                                                            \
    const int x = int(gid.x), y = int(gid.y);                         \
    if (x >= w || y >= h) return;                                     \
    const uint i = uint(y) * uint(w) + uint(x);                       \
    const uint z = gid.z;                                             \
    (void)z;
#define ID1 uint j [[thread_position_in_grid]]

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float clampf(float v, float lo, float hi) { return fmin(fmax(v, lo), hi); }

// erf (Metal has none): Abramowitz & Stegun 7.1.26, absolute error below 1.5e-7
inline float erf_(float v) {
    const float ax = fabs(v);
    const float t = 1.f / (1.f + 0.3275911f * ax);
    const float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t +
                        0.254829592f) * t;
    const float r = 1.f - poly * exp(-ax * ax);
    return copysign(r, v);
}

// ------------------------------------------------------------------ basic ops

constant float OPPm[3][3] = {{0.57735026919f, 0.57735026919f, 0.57735026919f},
                             {0.70710678119f, 0.f, -0.70710678119f},
                             {0.40824829046f, -0.81649658093f, 0.40824829046f}};

kernel void k_opp(device const float* in B(0), device float* out B(1), constant int& w B(2), constant int& h B(3),
                  constant int& inverse B(4), GID) {
    XY;
    const uint pl = uint(w) * uint(h);
    float a = in[i], b = in[i + pl], c = in[i + 2 * pl];
    for (int k = 0; k < 3; ++k)
        out[i + k * pl] = inverse ? OPPm[0][k] * a + OPPm[1][k] * b + OPPm[2][k] * c
                                  : OPPm[k][0] * a + OPPm[k][1] * b + OPPm[k][2] * c;
}

kernel void k_mean(device const float* in B(0), device float* out B(1), constant int& w B(2), constant int& h B(3),
                   constant int& c B(4), GID) {
    XY;
    const uint pl = uint(w) * uint(h);
    float s = 0;
    for (int k = 0; k < c; ++k) s += in[i + k * pl];
    out[i] = s / c;
}

kernel void k_box_h(device const float* in B(0), device float* out B(1), constant int& w B(2), constant int& h B(3),
                    constant int& r B(4), GID) {
    XY;
    device const float* row = in + z * uint(w) * uint(h) + uint(y) * uint(w);
    float s = 0;
    for (int d = -r; d <= r; ++d) s += row[clampi(x + d, 0, w - 1)];
    out[z * uint(w) * uint(h) + i] = s / float(2 * r + 1);
}

kernel void k_box_v(device const float* in B(0), device float* out B(1), constant int& w B(2), constant int& h B(3),
                    constant int& r B(4), GID) {
    XY;
    device const float* pl = in + z * uint(w) * uint(h);
    float s = 0;
    for (int d = -r; d <= r; ++d) s += pl[uint(clampi(y + d, 0, h - 1)) * uint(w) + uint(x)];
    out[z * uint(w) * uint(h) + i] = s / float(2 * r + 1);
}

struct Kern {
    int r;
    float k[64];
};

kernel void k_sep_h(device const float* in B(0), device float* out B(1), constant int& w B(2), constant int& h B(3),
                    constant Kern& K B(4), GID) {
    XY;
    device const float* row = in + z * uint(w) * uint(h) + uint(y) * uint(w);
    float s = 0;
    for (int d = -K.r; d <= K.r; ++d) s += K.k[d + K.r] * row[clampi(x + d, 0, w - 1)];
    out[z * uint(w) * uint(h) + i] = s;
}

kernel void k_sep_v(device const float* in B(0), device float* out B(1), constant int& w B(2), constant int& h B(3),
                    constant Kern& K B(4), GID) {
    XY;
    device const float* pl = in + z * uint(w) * uint(h);
    float s = 0;
    for (int d = -K.r; d <= K.r; ++d) s += K.k[d + K.r] * pl[uint(clampi(y + d, 0, h - 1)) * uint(w) + uint(x)];
    out[z * uint(w) * uint(h) + i] = s;
}

kernel void k_avgpool(device const float* in B(0), device float* out B(1), constant int& win B(2),
                      constant int& hin B(3), constant int& w B(4), constant int& h B(5), constant int& s B(6), GID) {
    XY;
    device const float* pl = in + z * uint(win) * uint(hin);
    float acc = 0;
    for (int jj = 0; jj < s; ++jj)
        for (int q = 0; q < s; ++q) acc += pl[uint(y * s + jj) * uint(win) + uint(x * s + q)];
    out[z * uint(w) * uint(h) + i] = acc / float(s * s);
}

kernel void k_resize(device const float* in B(0), device float* out B(1), constant int& win B(2),
                     constant int& hin B(3), constant int& w B(4), constant int& h B(5), constant float& mul B(6),
                     GID) {
    XY;
    device const float* pl = in + z * uint(win) * uint(hin);
    float sx = fmax(0.f, (x + 0.5f) * (float(win) / w) - 0.5f);
    float sy = fmax(0.f, (y + 0.5f) * (float(hin) / h) - 0.5f);
    int x0 = min(int(sx), win - 1), y0 = min(int(sy), hin - 1);
    int x1 = min(x0 + 1, win - 1), y1 = min(y0 + 1, hin - 1);
    float lx = sx - x0, ly = sy - y0;
    float a = pl[uint(y0) * uint(win) + uint(x0)] * (1 - lx) + pl[uint(y0) * uint(win) + uint(x1)] * lx;
    float b = pl[uint(y1) * uint(win) + uint(x0)] * (1 - lx) + pl[uint(y1) * uint(win) + uint(x1)] * lx;
    out[z * uint(w) * uint(h) + i] = (a * (1 - ly) + b * ly) * mul;
}

inline float sample_border(device const float* p, int w, int h, float sx, float sy) {
    sx = clampf(sx, 0.f, float(w - 1));
    sy = clampf(sy, 0.f, float(h - 1));
    int x0 = int(sx), y0 = int(sy);
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float fx = sx - x0, fy = sy - y0;
    device const float* r0 = p + uint(y0) * uint(w);
    device const float* r1 = p + uint(y1) * uint(w);
    return (r0[x0] * (1 - fx) + r0[x1] * fx) * (1 - fy) + (r1[x0] * (1 - fx) + r1[x1] * fx) * fy;
}

kernel void k_warp(device const float* img B(0), device const float* flow B(1), device float* out B(2),
                   device float* inside B(3), constant int& w B(4), constant int& h B(5), constant int& c B(6),
                   constant int& has_inside B(7), GID) {
    XY;
    const uint pl = uint(w) * uint(h);
    float sx = x + flow[i], sy = y + flow[i + pl];
    for (int k = 0; k < c; ++k) out[i + k * pl] = sample_border(img + k * pl, w, h, sx, sy);
    if (has_inside) inside[i] = (sx >= -0.5f && sx <= w - 0.5f && sy >= -0.5f && sy <= h - 0.5f) ? 1.f : 0.f;
}

// central differences, end columns / rows repeating their neighbour
inline float gx_at(device const float* p, int w, int x, int y) {
    if (w < 3) return 0.f;
    int xx = clampi(x, 1, w - 2);
    return 0.5f * (p[uint(y) * uint(w) + uint(xx + 1)] - p[uint(y) * uint(w) + uint(xx - 1)]);
}
inline float gy_at(device const float* p, int w, int h, int x, int y) {
    if (h < 3) return 0.f;
    int yy = clampi(y, 1, h - 2);
    return 0.5f * (p[uint(yy + 1) * uint(w) + uint(x)] - p[uint(yy - 1) * uint(w) + uint(x)]);
}

kernel void k_lk_prod(device const float* i0 B(0), device const float* i1w B(1), device float* prod B(2),
                      constant int& w B(3), constant int& h B(4), GID) {
    XY;
    const uint pl = uint(w) * uint(h);
    float gx = 0.5f * (gx_at(i1w, w, x, y) + gx_at(i0, w, x, y));
    float gy = 0.5f * (gy_at(i1w, w, h, x, y) + gy_at(i0, w, h, x, y));
    float t = i1w[i] - i0[i];
    prod[i] = gx * gx;
    prod[i + pl] = gx * gy;
    prod[i + 2 * pl] = gy * gy;
    prod[i + 3 * pl] = gx * t;
    prod[i + 4 * pl] = gy * t;
}

kernel void k_lk_solve(device const float* Sm B(0), device const float* flow B(1), device float* weighted B(2),
                       constant int& w B(3), constant int& h B(4), GID) {
    XY;
    const uint pl = uint(w) * uint(h);
    float a11 = Sm[i] + 1e-4f, a12 = Sm[i + pl], a22 = Sm[i + 2 * pl] + 1e-4f;
    float b1 = Sm[i + 3 * pl], b2 = Sm[i + 4 * pl];
    float det = a11 * a22 - a12 * a12;
    float du = clampf(-(a22 * b1 - a12 * b2) / det, -2.f, 2.f);
    float dv = clampf(-(a11 * b2 - a12 * b1) / det, -2.f, 2.f);
    float c = fmax(0.f, det / (a11 + a22));
    weighted[i] = (flow[i] + du) * c;
    weighted[i + pl] = (flow[i + pl] + dv) * c;
    weighted[i + 2 * pl] = c;
}

kernel void k_lk_norm(device const float* wb B(0), device float* flow B(1), constant int& w B(2),
                      constant int& h B(3), GID) {
    XY;
    const uint pl = uint(w) * uint(h);
    float c = fmax(wb[i + 2 * pl], 1e-12f);
    flow[i] = wb[i] / c;
    flow[i + pl] = wb[i + pl] / c;
}

kernel void k_flowluma(device const float* rgb B(0), device float* out B(1), constant int& w B(2),
                       constant int& h B(3), constant float& lo B(4), constant float& range B(5), GID) {
    XY;
    const uint pl = uint(w) * uint(h);
    float v = (rgb[i] + rgb[i + pl] + rgb[i + 2 * pl]) / 3.f;
    out[i] = pow(clampf((v - lo) / range, 0.f, 1.f), 1.f / 2.2f);
}

kernel void k_diff2(device const float* a B(0), device const float* b B(1), device float* out B(2),
                    constant int& w B(3), constant int& h B(4), GID) {
    XY;
    const uint o = z * uint(w) * uint(h) + i;
    float d = a[o] - b[o];
    out[o] = d * d;
}

kernel void k_sub(device const float* a B(0), device const float* b B(1), device float* out B(2),
                  constant uint& n B(3), ID1) {
    if (j < n) out[j] = a[j] - b[j];
}
kernel void k_sq(device const float* a B(0), device float* out B(1), constant uint& n B(2), ID1) {
    if (j < n) out[j] = a[j] * a[j];
}
kernel void k_add(device float* a B(0), device const float* b B(1), constant uint& n B(2), ID1) {
    if (j < n) a[j] += b[j];
}
kernel void k_fill(device float* a B(0), constant float& v B(1), constant uint& n B(2), ID1) {
    if (j < n) a[j] = v;
}
// not in fd_cuda.cu (cudaMemcpyAsync there)
kernel void k_copy(device const float* a B(0), device float* out B(1), constant uint& n B(2), ID1) {
    if (j < n) out[j] = a[j];
}

// ------------------------------------------------------------------ per-pixel profiles

struct Prof {
    float centres[BANDS];
    float p[BANDS * 3];
    int C;
};

inline float prof_at(constant Prof& P, float L, int k) {
    float xx = clampf(L, P.centres[0], P.centres[BANDS - 1]);
    int hi = 0;
    while (hi < BANDS && P.centres[hi] < xx) ++hi;  // lower_bound
    hi = clampi(hi, 1, BANDS - 1);
    int lo = hi - 1;
    float t = (xx - P.centres[lo]) / fmax(P.centres[hi] - P.centres[lo], 1e-9f);
    return P.p[lo * P.C + k] * (1 - t) + P.p[hi * P.C + k] * t;
}

kernel void k_per_pixel(device const float* luma B(0), device float* out B(1), constant int& w B(2),
                        constant int& h B(3), constant Prof& P B(4), GID) {
    XY;
    for (int k = 0; k < P.C; ++k) out[i + uint(k) * uint(w) * uint(h)] = prof_at(P, luma[i], k);
}

// ------------------------------------------------------------------ temporal accumulation

kernel void k_temporal(device const float* ref B(0), device const float* wj B(1), device const float* inside B(2),
                       device const float* d2 B(3), device const float* match B(4), device float* acc B(5),
                       device float* wsum B(6), device float* wsq B(7), device float* noise B(8),
                       device float* nerr B(9), constant int& w B(10), constant int& h B(11),
                       constant int& average B(12), constant int& nearest B(13), constant int& first B(14),
                       constant float& tol B(15), GID) {
    XY;
    const uint pl = uint(w) * uint(h);
    float err = (d2[i] / match[i] + d2[i + pl] / match[i + pl] + d2[i + 2 * pl] / match[i + 2 * pl]) / 3.f;
    if (average) {
        float ex = fmax(err - 1.f, 0.f) / (0.5f * tol);
        float wt = exp(-ex * ex) * inside[i];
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

kernel void k_finalize(device const float* acc B(0), device const float* wsum B(1), device const float* wsq B(2),
                       device float* fused B(3), device float* neff B(4), constant int& w B(5), constant int& h B(6),
                       GID) {
    XY;
    const uint pl = uint(w) * uint(h);
    float s = wsum[i];
    for (int k = 0; k < 3; ++k) fused[i + k * pl] = acc[i + k * pl] / s;
    neff[i] = s * s / wsq[i];
}

// ------------------------------------------------------------------ wavelet

constant float B3[5] = {1 / 16.f, 4 / 16.f, 6 / 16.f, 4 / 16.f, 1 / 16.f};

inline int refl(int v, int n, int reflect) {
    if (reflect) {
        if (v < 0) return -v;
        if (v >= n) return 2 * (n - 1) - v;
        return v;
    }
    return clampi(v, 0, n - 1);
}

kernel void k_atrous_v(device const float* in B(0), device float* out B(1), constant int& w B(2),
                       constant int& h B(3), constant int& step B(4), constant int& reflect B(5), GID) {
    XY;
    device const float* pl = in + z * uint(w) * uint(h);
    float s = 0;
    for (int k = 0; k < 5; ++k) s += B3[k] * pl[uint(refl(y + (k - 2) * step, h, reflect)) * uint(w) + uint(x)];
    out[z * uint(w) * uint(h) + i] = s;
}

kernel void k_atrous_h(device const float* in B(0), device float* out B(1), constant int& w B(2),
                       constant int& h B(3), constant int& step B(4), constant int& reflect B(5), GID) {
    XY;
    device const float* row = in + z * uint(w) * uint(h) + uint(y) * uint(w);
    float s = 0;
    for (int k = 0; k < 5; ++k) s += B3[k] * row[refl(x + (k - 2) * step, w, reflect)];
    out[z * uint(w) * uint(h) + i] = s;
}

kernel void k_keep(device const float* detail B(0), device const float* energy B(1), device const float* luma B(2),
                   device const float* left B(3), device float* result B(4), constant int& w B(5),
                   constant int& h B(6), constant Prof& P B(7), constant float& g0 B(8), constant float& g1 B(9),
                   constant float& g2 B(10), constant int& pilot B(11), constant int& has_left B(12), GID) {
    XY;
    const uint pl = uint(w) * uint(h);
    const float l = has_left ? left[i] : 1.f;
    const float gains[3] = {g0, g1, g2};
    for (int k = 0; k < 3; ++k) {
        float s = prof_at(P, luma[i], k) * l * gains[k];
        float np = s * s, en = fmax(energy[i + k * pl], 0.f);
        float keep = pilot ? en / fmax(en + np, 1e-20f) : clampf((en - np) / fmax(en, 1e-20f), 0.f, 1.f);
        result[i + k * pl] += detail[i + k * pl] * keep;
    }
}

kernel void k_left(device const float* neff B(0), device float* left B(1), constant int& w B(2),
                   constant int& h B(3), GID) {
    XY;
    left[i] = rsqrt(fmax(neff[i], 1.f));
}

kernel void k_sigma(device const float* match B(0), device float* sigma B(1), constant int& w B(2),
                    constant int& h B(3), GID) {
    XY;
    for (int k = 0; k < 3; ++k) {
        uint o = i + uint(k) * uint(w) * uint(h);
        sigma[o] = sqrt(match[o] / 2.f);
    }
}

kernel void k_clampmin(device float* a B(0), constant int& w B(1), constant int& h B(2), constant float& lo B(3),
                       GID) {
    XY;
    for (int k = 0; k < 3; ++k) {
        uint o = i + uint(k) * uint(w) * uint(h);
        a[o] = fmax(a[o], lo);
    }
}

kernel void k_unclip(device float* v B(0), device const float* sigma B(1), constant int& w B(2),
                     constant int& h B(3), constant float& strength B(4), GID) {
    XY;
    for (int k = 0; k < 3; ++k) {
        uint o = i + uint(k) * uint(w) * uint(h);
        float s = fmax(sigma[o], 1e-6f), val = v[o];
        const float u = fmax(val, UNCLIP_FLOOR * s);  // see unclip_blacks (fd_core.cpp)
        float m = u;
        for (int it = 0; it < 8; ++it) {
            float zz = m / s;
            float Phi = 0.5f * (1 + erf_(zz / 1.41421356f));
            float phi = exp(-0.5f * zz * zz) * 0.3989422804f;
            m -= (m * Phi + s * phi - u) / fmax(Phi, 1e-3f);
        }
        m = fmin(m, u) - (u - val);
        v[o] = val + (m - val) * strength;
    }
}

// ------------------------------------------------------------------ cubic warp, detail recovery, sharpening

inline float cubic_nr(float t) { return ((CUBIC_A + 2) * t - (CUBIC_A + 3)) * t * t + 1; }
inline float cubic_fr(float t) { return ((CUBIC_A * t - 5 * CUBIC_A) * t + 8 * CUBIC_A) * t - 4 * CUBIC_A; }

kernel void k_warp_cubic(device const float* img B(0), device const float* flow B(1), device float* out B(2),
                         device float* inside B(3), constant int& w B(4), constant int& h B(5), constant int& c B(6),
                         constant int& has_inside B(7), GID) {
    XY;
    const uint pl = uint(w) * uint(h);
    float sx = x + flow[i], sy = y + flow[i + pl];
    float cx = clampf(sx, 0.f, float(w - 1)), cy = clampf(sy, 0.f, float(h - 1));
    float x0f = floor(cx), y0f = floor(cy);
    const float tx = cx - x0f, ty = cy - y0f;
    const float wx[4] = {cubic_fr(tx + 1), cubic_nr(tx), cubic_nr(1 - tx), cubic_fr(2 - tx)};
    const float wy[4] = {cubic_fr(ty + 1), cubic_nr(ty), cubic_nr(1 - ty), cubic_fr(2 - ty)};
    int x0 = int(x0f), y0 = int(y0f), xs[4];
    for (int t = 0; t < 4; ++t) xs[t] = clampi(x0 + t - 1, 0, w - 1);
    for (int k = 0; k < c; ++k) {
        device const float* p = img + k * pl;
        float acc = 0;
        for (int jj = 0; jj < 4; ++jj) {
            device const float* row = p + uint(clampi(y0 + jj - 1, 0, h - 1)) * uint(w);
            float r = 0;
            for (int t = 0; t < 4; ++t) r += row[xs[t]] * wx[t];
            acc += r * wy[jj];
        }
        out[i + k * pl] = acc;
    }
    if (has_inside) inside[i] = (sx >= -0.5f && sx <= w - 0.5f && sy >= -0.5f && sy <= h - 0.5f) ? 1.f : 0.f;
}

kernel void k_bright(device const float* rgb B(0), device float* out B(1), constant int& w B(2), constant int& h B(3),
                     GID) {
    XY;
    const uint pl = uint(w) * uint(h);
    out[i] = OPPm[0][0] * rgb[i] + OPPm[0][1] * rgb[i + pl] + OPPm[0][2] * rgb[i + 2 * pl];
}

kernel void k_cohprod(device const float* d B(0), device float* J B(1), constant int& w B(2), constant int& h B(3),
                      GID) {
    XY;
    const uint pl = uint(w) * uint(h);
    float gx = gx_at(d, w, x, y), gy = gy_at(d, w, h, x, y);
    J[i] = gx * gx;
    J[i + pl] = gx * gy;
    J[i + 2 * pl] = gy * gy;
}

kernel void k_pairs(device const float* od B(0), device const float* seen B(1), device float* out B(2),
                    constant int& w B(3), constant int& h B(4), constant int& K B(5), GID) {
    XY;
    const uint pl = uint(w) * uint(h);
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

kernel void k_keep_look(device const float* detail B(0), device const float* energy B(1),
                        device const float* luma B(2), device const float* left B(3), device const float* fe B(4),
                        device const float* J B(5), device const float* P B(6), device float* result B(7),
                        device float* plain B(8), constant int& w B(9), constant int& h B(10),
                        constant Prof& Pr B(11), constant float& g0 B(12), constant float& g1 B(13),
                        constant float& g2 B(14), constant float& det B(15), constant float& sharpen B(16),
                        constant float& sw B(17), constant int& has_left B(18), constant int& has_P B(19),
                        constant int& has_plain B(20), GID) {
    XY;
    const uint pl = uint(w) * uint(h);
    const float l = has_left ? left[i] : 1.f;
    const float gains[3] = {g0, g1, g2};
    float keeps[3];
    for (int k = 0; k < 3; ++k) {
        float s = prof_at(Pr, luma[i], k) * l * gains[k];
        float np = s * s, en = fmax(energy[i + k * pl], 0.f);
        keeps[k] = en / fmax(en + np, 1e-20f);
    }
    const float s0 = prof_at(Pr, luma[i], 0), ln = s0 * l, np0 = (ln * g0) * (ln * g0);
    float k0 = keeps[0];
    if (det > 0) {
        float f = fmax(fe[i], 0.f);
        float stands = clampf((f - np0) / fmax(f, 1e-20f), 0.f, 1.f);
        float a = J[i], b = J[i + pl], c = J[i + 2 * pl];
        float coh = clampf(((a - c) * (a - c) + 4 * b * b) / fmax((a + c) * (a + c), 1e-30f), 0.f, 1.f);
        float sure = clampf((coh - COH_LO) / (COH_HI - COH_LO), 0.f, 1.f) * stands;
        if (has_P) {
            float pw = P[i + pl];
            float picture = pw > 0.25f ? P[i] / fmax(pw, 1e-3f) : 0.f;
            float held = fmax(picture - AGREE_FLOOR * s0 * s0, 0.f);
            sure = fmax(sure, held / fmax(held + np0, 1e-20f));
        }
        k0 += det * sure * (1 - k0);
    }
    if (has_plain) plain[i] += detail[i] * k0;
    if (sharpen > 0 && sw > 0.01f) {
        float pe = fmax(energy[i], 0.f);
        float snr = pe / fmax(pe + SHARPEN_SNR * ln * ln, 1e-20f);
        k0 *= 1 + sharpen * sw * snr;
    }
    keeps[0] = k0;
    for (int k = 0; k < 3; ++k) result[i + k * pl] += detail[i + k * pl] * keeps[k];
}

kernel void k_minmax_h(device const float* in B(0), device float* out B(1), constant int& w B(2),
                       constant int& h B(3), constant int& r B(4), constant int& mx B(5), GID) {
    XY;
    device const float* row = in + uint(y) * uint(w);
    float m = row[x];
    for (int d = -r; d <= r; ++d) {
        float v = row[clampi(x + d, 0, w - 1)];
        m = mx ? fmax(m, v) : fmin(m, v);
    }
    out[i] = m;
}

kernel void k_minmax_v(device const float* in B(0), device float* out B(1), constant int& w B(2),
                       constant int& h B(3), constant int& r B(4), constant int& mx B(5), GID) {
    XY;
    float m = in[i];
    for (int d = -r; d <= r; ++d) {
        float v = in[uint(clampi(y + d, 0, h - 1)) * uint(w) + uint(x)];
        m = mx ? fmax(m, v) : fmin(m, v);
    }
    out[i] = m;
}

kernel void k_halo(device float* v B(0), device const float* hi B(1), device const float* lo B(2),
                   constant int& w B(3), constant int& h B(4), constant float& halo B(5), GID) {
    XY;
    float room = (hi[i] - lo[i]) * halo;
    v[i] = fmin(fmax(v[i], lo[i] - room), hi[i] + room);
}

// ------------------------------------------------------------------ frames in, statistics out

// Host picture (rows in memory order, `pitch` apart) to RGB planes, top row first. depth: Depth's order.
kernel void k_unpack(device const uchar* raw B(0), constant uint& pitch B(1), constant int& depth B(2),
                     constant int& nc B(3), constant int& red B(4), constant int& flip B(5), device float* out B(6),
                     constant int& w B(7), constant int& h B(8), GID) {
    XY;
    device const uchar* row = raw + uint(flip ? h - 1 - y : y) * pitch;
    const uint pl = uint(w) * uint(h);
    for (int k = 0; k < 3; ++k) {
        const uint e = uint(x) * uint(nc) + uint(nc >= 3 ? k + red : 0);
        float v;
        switch (depth) {
            case 0: v = row[e] / 255.f; break;
            case 1: v = ((device const ushort*)row)[e] / 65535.f; break;
            case 2: v = float(as_type<half>(((device const ushort*)row)[e])); break;
            case 4: v = ((device const ushort*)row)[e] / 32768.f; break;
            default: v = ((device const float*)row)[e];
        }
        if (!isfinite(v)) v = 0.f;  // as finite_or (fd_core.cpp)
        out[k * pl + i] = v;
    }
}

kernel void k_gather(device const float* v B(0), constant uint& plane B(1), constant int& C B(2),
                     device const uint* idx B(3), constant uint& N B(4), device float* out B(5), ID1) {
    if (j >= N) return;
    const uint i = idx[j];
    for (int k = 0; k < C; ++k) out[k * N + j] = v[k * plane + i];
}

kernel void k_valid(device const float* nerr B(0), device uchar* out B(1), constant uint& n B(2), ID1) {
    if (j < n) out[j] = nerr[j] < 1.3f;
}
