// Flomfy Denoise core. See fd_core.h. Mirrors denoise.py function by function (same names where possible).
#include "fd_core.h"
#include "fd_internal.h"
#include "fd_timing.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <thread>
#include <cstdlib>
#include <string>

namespace fd {

static const float INF = std::numeric_limits<float>::infinity();

// ------------------------------------------------------------------ thread pool

namespace {
class Pool {
public:
    explicit Pool(int n) { start(n); }
    ~Pool() { stop(); }
    void resize(int n) { stop(); start(n); }
    int size() const { return int(workers_.size()) + 1; }

    // fn(begin, end) over [0, n) in chunks; the calling thread works too.
    void run(int n, const std::function<void(int, int)>& fn) {
        if (n <= 0) return;
        int parts = std::min(n, size() * 4);
        if (parts <= 1 || workers_.empty()) { fn(0, n); return; }
        std::unique_lock<std::mutex> job_lock(job_mutex_);  // one parallel loop at a time
        {
            std::lock_guard<std::mutex> lk(m_);
            fn_ = &fn; n_ = n; parts_ = parts; next_ = 0; done_ = 0; ++gen_;
        }
        cv_.notify_all();
        work();
        std::unique_lock<std::mutex> lk(m_);
        done_cv_.wait(lk, [&] { return done_ == parts_; });
        fn_ = nullptr;
    }

private:
    void work() {
        for (;;) {
            int part = next_.fetch_add(1);
            if (part >= parts_) return;
            int b = int(int64_t(n_) * part / parts_), e = int(int64_t(n_) * (part + 1) / parts_);
            (*fn_)(b, e);
            std::lock_guard<std::mutex> lk(m_);
            if (++done_ == parts_) done_cv_.notify_all();
        }
    }
    void start(int n) {
        if (n <= 0) n = int(std::max(1u, std::thread::hardware_concurrency()));
        quit_ = false;
        for (int i = 0; i < n - 1; ++i)
            workers_.emplace_back([this] {
                uint64_t seen = 0;
                for (;;) {
                    {
                        std::unique_lock<std::mutex> lk(m_);
                        cv_.wait(lk, [&] { return quit_ || (gen_ != seen && fn_); });
                        if (quit_) return;
                        seen = gen_;
                    }
                    work();
                }
            });
    }
    void stop() {
        { std::lock_guard<std::mutex> lk(m_); quit_ = true; }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
        workers_.clear();
    }
    std::vector<std::thread> workers_;
    std::mutex m_, job_mutex_;
    std::condition_variable cv_, done_cv_;
    const std::function<void(int, int)>* fn_ = nullptr;
    int n_ = 0, parts_ = 0, done_ = 0;
    std::atomic<int> next_{0};
    uint64_t gen_ = 0;
    bool quit_ = false;
};

Pool& pool() {
    static Pool p(0);
    return p;
}

template <class F>
void par_rows(int rows, F f) {  // f(y) for every row
    pool().run(rows, [&](int b, int e) { for (int y = b; y < e; ++y) f(y); });
}
}  // namespace

void set_threads(int n) { pool().resize(n); }

// ------------------------------------------------------------------ small image ops

static const float OPP[3][3] = {{0.57735026919f, 0.57735026919f, 0.57735026919f},
                                {0.70710678119f, 0.f, -0.70710678119f},
                                {0.40824829046f, -0.81649658093f, 0.40824829046f}};

static Img to_opp(const Img& rgb) {
    Img o(rgb.w, rgb.h, 3);
    size_t n = rgb.plane();
    const float *r = rgb.ch(0), *g = rgb.ch(1), *b = rgb.ch(2);
    float *a = o.ch(0), *c1 = o.ch(1), *c2 = o.ch(2);
    par_rows(rgb.h, [&](int y) {
        for (size_t i = size_t(y) * rgb.w, e = i + rgb.w; i < e; ++i) {
            a[i] = OPP[0][0] * r[i] + OPP[0][1] * g[i] + OPP[0][2] * b[i];
            c1[i] = OPP[1][0] * r[i] + OPP[1][1] * g[i] + OPP[1][2] * b[i];
            c2[i] = OPP[2][0] * r[i] + OPP[2][1] * g[i] + OPP[2][2] * b[i];
        }
    });
    (void)n;
    return o;
}

static Img from_opp(const Img& o) {
    Img rgb(o.w, o.h, 3);
    const float *a = o.ch(0), *c1 = o.ch(1), *c2 = o.ch(2);
    float *r = rgb.ch(0), *g = rgb.ch(1), *b = rgb.ch(2);
    par_rows(o.h, [&](int y) {
        for (size_t i = size_t(y) * o.w, e = i + o.w; i < e; ++i) {
            r[i] = OPP[0][0] * a[i] + OPP[1][0] * c1[i] + OPP[2][0] * c2[i];
            g[i] = OPP[0][1] * a[i] + OPP[1][1] * c1[i] + OPP[2][1] * c2[i];
            b[i] = OPP[0][2] * a[i] + OPP[1][2] * c1[i] + OPP[2][2] * c2[i];
        }
    });
    return rgb;
}

static Img mean_channels(const Img& t) {
    Img m(t.w, t.h, 1);
    float* o = m.ch(0);
    par_rows(t.h, [&](int y) {
        for (size_t i = size_t(y) * t.w, e = i + t.w; i < e; ++i) {
            float s = 0;
            for (int k = 0; k < t.c; ++k) s += t.ch(k)[i];
            o[i] = s / t.c;
        }
    });
    return m;
}

// Mean over a (2r+1)^2 box, edges repeated (as box() in denoise.py).
static Img box(const Img& t, int r) {
    if (r <= 0) return t;
    Img tmp(t.w, t.h, t.c), out(t.w, t.h, t.c);
    const int w = t.w, h = t.h;
    const float inv = 1.f / float(2 * r + 1);
    for (int k = 0; k < t.c; ++k) {
        const float* s = t.ch(k);
        float* m = tmp.ch(k);
        par_rows(h, [&](int y) {
            const float* row = s + size_t(y) * w;
            float* o = m + size_t(y) * w;
            double acc = 0;
            for (int i = -r; i <= r; ++i) acc += row[std::clamp(i, 0, w - 1)];
            for (int x = 0; x < w; ++x) {
                o[x] = float(acc * inv);
                acc += row[std::min(x + r + 1, w - 1)] - row[std::max(x - r, 0)];
            }
        });
        float* d = out.ch(k);
        pool().run(w, [&](int b, int e) {
            std::vector<double> acc(e - b, 0.0);
            for (int i = -r; i <= r; ++i) {
                const float* row = m + size_t(std::clamp(i, 0, h - 1)) * w;
                for (int x = b; x < e; ++x) acc[x - b] += row[x];
            }
            for (int y = 0; y < h; ++y) {
                float* o = d + size_t(y) * w;
                const float* add = m + size_t(std::min(y + r + 1, h - 1)) * w;
                const float* sub = m + size_t(std::max(y - r, 0)) * w;
                for (int x = b; x < e; ++x) {
                    o[x] = float(acc[x - b] * inv);
                    acc[x - b] += add[x] - sub[x];
                }
            }
        });
    }
    return out;
}

std::vector<float> gauss(float sigma) {
    int r = std::max(1, int(std::ceil(2.5f * sigma)));
    std::vector<float> k(2 * r + 1);
    float s = 0;
    for (int i = -r; i <= r; ++i) s += (k[i + r] = std::exp(-0.5f * (i / sigma) * (i / sigma)));
    for (auto& x : k) x /= s;
    return k;
}

// Separable convolution, edges repeated (as _sep_blur).
static Img sep_blur(const Img& t, const std::vector<float>& k) {
    const int r = int(k.size() - 1) / 2, w = t.w, h = t.h;
    Img tmp(w, h, t.c), out(w, h, t.c);
    for (int c = 0; c < t.c; ++c) {
        const float* s = t.ch(c);
        float* m = tmp.ch(c);
        par_rows(h, [&](int y) {
            const float* row = s + size_t(y) * w;
            float* o = m + size_t(y) * w;
            for (int x = 0; x < w; ++x) {
                float acc = 0;
                if (x >= r && x < w - r)
                    for (int i = -r; i <= r; ++i) acc += k[i + r] * row[x + i];
                else
                    for (int i = -r; i <= r; ++i) acc += k[i + r] * row[std::clamp(x + i, 0, w - 1)];
                o[x] = acc;
            }
        });
        float* d = out.ch(c);
        par_rows(h, [&](int y) {
            float* o = d + size_t(y) * w;
            std::fill(o, o + w, 0.f);
            for (int i = -r; i <= r; ++i) {
                const float* row = m + size_t(std::clamp(y + i, 0, h - 1)) * w;
                const float kv = k[i + r];
                for (int x = 0; x < w; ++x) o[x] += kv * row[x];
            }
        });
    }
    return out;
}

// Central differences, the end columns / rows repeating their neighbour (as _grad).
static void grad(const Img& t, Img& gx, Img& gy) {
    const int w = t.w, h = t.h;
    gx = Img(w, h, 1);
    gy = Img(w, h, 1);
    const float* s = t.ch(0);
    float *ox = gx.ch(0), *oy = gy.ch(0);
    par_rows(h, [&](int y) {
        const float* row = s + size_t(y) * w;
        float* o = ox + size_t(y) * w;
        if (w >= 3) {
            for (int x = 1; x < w - 1; ++x) o[x] = 0.5f * (row[x + 1] - row[x - 1]);
            o[0] = o[1];
            o[w - 1] = o[w - 2];
        } else {
            std::fill(o, o + w, 0.f);
        }
        int yy = std::clamp(y, 1, std::max(1, h - 2));
        float* q = oy + size_t(y) * w;
        if (h >= 3) {
            const float* up = s + size_t(yy - 1) * w;
            const float* dn = s + size_t(yy + 1) * w;
            for (int x = 0; x < w; ++x) q[x] = 0.5f * (dn[x] - up[x]);
        } else {
            std::fill(q, q + w, 0.f);
        }
    });
}

// A sample position held to [lo, hi]; NaN goes to lo (as fminf / fmaxf on the GPU), so it can't index
// outside the frame.
static inline float clamp_pos(float v, float lo, float hi) { return std::fmin(std::fmax(v, lo), hi); }

// Bilinear sample with the coordinate clamped to the frame (grid_sample, border, align_corners=False).
static inline float sample_border(const float* p, int w, int h, float sx, float sy) {
    sx = clamp_pos(sx, 0.f, float(w - 1));
    sy = clamp_pos(sy, 0.f, float(h - 1));
    int x0 = int(sx), y0 = int(sy);
    int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    float fx = sx - x0, fy = sy - y0;
    const float* r0 = p + size_t(y0) * w;
    const float* r1 = p + size_t(y1) * w;
    return (r0[x0] * (1 - fx) + r0[x1] * fx) * (1 - fy) + (r1[x0] * (1 - fx) + r1[x1] * fx) * fy;
}

// img sampled at x + flow; flow is 2 planes (dx, dy). inside: 1 where the sample fell in the frame.
static Img warp(const Img& img, const Img& flow, Img* inside) {
    const int w = img.w, h = img.h;
    Img out(w, h, img.c);
    if (inside) *inside = Img(w, h, 1);
    const float *fx = flow.ch(0), *fy = flow.ch(1);
    par_rows(h, [&](int y) {
        for (int x = 0; x < w; ++x) {
            size_t i = size_t(y) * w + x;
            float sx = x + fx[i], sy = y + fy[i];
            for (int k = 0; k < img.c; ++k) out.ch(k)[i] = sample_border(img.ch(k), w, h, sx, sy);
            if (inside)
                inside->ch(0)[i] = (sx >= -0.5f && sx <= w - 0.5f && sy >= -0.5f && sy <= h - 0.5f) ? 1.f : 0.f;
        }
    });
    return out;
}

// Cubic convolution (CUBIC_A) at x + flow, the position held to the frame and taps to its edge (denoise.warp).
static inline void cubic_weights(float t, float w[4]) {
    const float a = CUBIC_A;
    auto near_ = [a](float x) { return ((a + 2) * x - (a + 3)) * x * x + 1; };
    auto far_ = [a](float x) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; };
    w[0] = far_(t + 1); w[1] = near_(t); w[2] = near_(1 - t); w[3] = far_(2 - t);
}

static Img warp_cubic(const Img& img, const Img& flow, Img* inside) {
    const int w = img.w, h = img.h;
    Img out(w, h, img.c);
    if (inside) *inside = Img(w, h, 1);
    const float *fx = flow.ch(0), *fy = flow.ch(1);
    par_rows(h, [&](int y) {
        for (int x = 0; x < w; ++x) {
            size_t i = size_t(y) * w + x;
            float sx = x + fx[i], sy = y + fy[i];
            float cx = clamp_pos(sx, 0.f, float(w - 1)), cy = clamp_pos(sy, 0.f, float(h - 1));
            float x0f = std::floor(cx), y0f = std::floor(cy);
            float wx[4], wy[4];
            cubic_weights(cx - x0f, wx);
            cubic_weights(cy - y0f, wy);
            int x0 = int(x0f), y0 = int(y0f), xs[4];
            for (int t = 0; t < 4; ++t) xs[t] = std::clamp(x0 + t - 1, 0, w - 1);
            for (int k = 0; k < img.c; ++k) {
                const float* p = img.ch(k);
                float acc = 0;
                for (int j = 0; j < 4; ++j) {
                    const float* row = p + size_t(std::clamp(y0 + j - 1, 0, h - 1)) * w;
                    float r = 0;
                    for (int t = 0; t < 4; ++t) r += row[xs[t]] * wx[t];
                    acc += r * wy[j];
                }
                out.ch(k)[i] = acc;
            }
            if (inside)
                inside->ch(0)[i] = (sx >= -0.5f && sx <= w - 0.5f && sy >= -0.5f && sy <= h - 0.5f) ? 1.f : 0.f;
        }
    });
    return out;
}

// Average of s x s blocks (avg_pool2d(s), size floored).
static Img avg_pool(const Img& t, int s) {
    Img out(t.w / s, t.h / s, t.c);
    const float inv = 1.f / float(s * s);
    for (int k = 0; k < t.c; ++k) {
        const float* p = t.ch(k);
        float* o = out.ch(k);
        par_rows(out.h, [&](int y) {
            for (int x = 0; x < out.w; ++x) {
                float acc = 0;
                for (int j = 0; j < s; ++j)
                    for (int i = 0; i < s; ++i) acc += p[size_t(y * s + j) * t.w + x * s + i];
                o[size_t(y) * out.w + x] = acc * inv;
            }
        });
    }
    return out;
}

// Bilinear resize (F.interpolate, bilinear, align_corners=False), values multiplied by `mul`.
static Img resize_bilinear(const Img& t, int w, int h, float mul) {
    Img out(w, h, t.c);
    const float sx = float(t.w) / w, sy = float(t.h) / h;
    std::vector<int> x0(w), x1(w);
    std::vector<float> lx(w);
    for (int x = 0; x < w; ++x) {
        float s = std::max(0.f, (x + 0.5f) * sx - 0.5f);
        x0[x] = std::min(int(s), t.w - 1);
        x1[x] = std::min(x0[x] + 1, t.w - 1);
        lx[x] = s - x0[x];
    }
    for (int k = 0; k < t.c; ++k) {
        const float* p = t.ch(k);
        float* o = out.ch(k);
        par_rows(h, [&](int y) {
            float s = std::max(0.f, (y + 0.5f) * sy - 0.5f);
            int y0 = std::min(int(s), t.h - 1), y1 = std::min(y0 + 1, t.h - 1);
            float ly = s - y0;
            const float* r0 = p + size_t(y0) * t.w;
            const float* r1 = p + size_t(y1) * t.w;
            float* q = o + size_t(y) * w;
            for (int x = 0; x < w; ++x) {
                float a = r0[x0[x]] * (1 - lx[x]) + r0[x1[x]] * lx[x];
                float b = r1[x0[x]] * (1 - lx[x]) + r1[x1[x]] * lx[x];
                q[x] = (a * (1 - ly) + b * ly) * mul;
            }
        });
    }
    return out;
}

// ------------------------------------------------------------------ brightness bands

// torch.quantile (linear) of sorted values
static float quantile_sorted(const std::vector<float>& s, double q) {
    if (s.empty()) return 0.f;
    double pos = q * double(s.size() - 1);
    size_t lo = size_t(std::floor(pos)), hi = std::min(lo + 1, s.size() - 1);
    double f = pos - double(lo);
    return float(s[lo] + (s[hi] - s[lo]) * f);
}

Bands band_edges(const Img& luma) {
    size_t n = luma.plane(), step = std::max<size_t>(1, n / 200000);
    std::vector<float> s;
    s.reserve(n / step + 1);
    for (size_t i = 0; i < n; i += step)
        if (std::isfinite(luma.ch(0)[i])) s.push_back(luma.ch(0)[i]);  // NaN would break the sort
    if (s.empty()) s.push_back(0.f);
    std::sort(s.begin(), s.end());
    Bands b;
    for (int k = 0; k <= 2 * BANDS; ++k) {
        float q = quantile_sorted(s, double(k) / (2 * BANDS));
        if (k % 2 == 0) b.edges[k / 2] = q;
        else b.centres[k / 2] = q;
    }
    b.edges[0] = -INF;
    b.edges[BANDS] = INF;
    float run = -INF;
    for (int k = 0; k < BANDS; ++k) {
        float c = b.centres[k] + float(k) * 1e-7f;
        run = std::max(run, c);
        b.centres[k] = run;
    }
    return b;
}

static inline int bucket(const Bands& b, float x) {  // torch.bucketize(x, inner edges): #edges < x
    int i = 0;
    while (i < BANDS - 1 && b.edges[i + 1] < x) ++i;
    return i;
}

// The pixels each band's statistics look at: every pixel where valid (optional), stepped down to ~400k.
Samples band_samples(const Img& luma, const Bands& b, const std::vector<uint8_t>* valid) {
    const size_t n = luma.plane();
    size_t kept = n;
    if (valid) {
        kept = 0;
        for (size_t i = 0; i < n; ++i) kept += (*valid)[i] != 0;
    }
    const size_t step = std::max<size_t>(1, kept / 400000);
    std::vector<std::vector<uint32_t>> members(BANDS);
    // the j-th kept pixel is taken when j % step == 0 (as band_profile always did)
    size_t j = 0;
    for (size_t i = 0; i < n; ++i) {
        if (valid && !(*valid)[i]) continue;
        if (j++ % step) continue;
        members[bucket(b, luma.ch(0)[i])].push_back(uint32_t(i));
    }
    Samples s;
    for (int band = 0; band < BANDS; ++band) {
        s.start[band] = s.index.size();
        s.index.insert(s.index.end(), members[band].begin(), members[band].end());
    }
    s.start[BANDS] = s.index.size();
    return s;
}

// Per band and channel: `stat` of the values gathered at the samples. (BANDS x C), row-major.
std::vector<float> profile_from_samples(const float* vals, int C, const Samples& smp, Stat stat) {
    const size_t N = smp.index.size();
    std::vector<float> out(size_t(BANDS) * C, std::numeric_limits<float>::quiet_NaN());
    pool().run(BANDS * C, [&](int bb, int ee) {
        std::vector<float> sel;
        for (int job = bb; job < ee; ++job) {
            int band = job / C, k = job % C;
            const size_t b0 = smp.start[band], b1 = smp.start[band + 1];
            if (b1 - b0 < 64) continue;
            sel.clear();
            const float* v = vals + size_t(k) * N;
            for (size_t j = b0; j < b1; ++j)
                if (std::isfinite(v[j])) sel.push_back(stat == MAD ? std::fabs(v[j]) : v[j]);  // NaN breaks sorts
            if (sel.size() < 64) continue;
            float r;
            if (stat == LOW) {
                std::sort(sel.begin(), sel.end());
                r = quantile_sorted(sel, 0.2);
            } else {  // torch.median: the lower middle element
                size_t mid = (sel.size() - 1) / 2;
                std::nth_element(sel.begin(), sel.begin() + mid, sel.end());
                r = sel[mid];
                if (stat == MAD) r /= 0.6745f;
            }
            out[size_t(band) * C + k] = r;
        }
    });
    std::vector<int> good;
    for (int band = 0; band < BANDS; ++band)
        if (!std::isnan(out[size_t(band) * C])) good.push_back(band);
    if (good.empty()) return std::vector<float>(size_t(BANDS) * C, 0.f);
    for (int band = 0; band < BANDS; ++band) {
        if (!std::isnan(out[size_t(band) * C])) continue;
        int best = good[0];
        for (int g : good)
            if (std::abs(g - band) < std::abs(best - band)) best = g;
        for (int k = 0; k < C; ++k) out[size_t(band) * C + k] = out[size_t(best) * C + k];
    }
    return out;
}

// Per band and channel: `stat` of values over the pixels where valid (optional). (BANDS x C), row-major.
std::vector<float> band_profile(const Img& values, const Img& luma, const Bands& b, Stat stat,
                                const std::vector<uint8_t>* valid) {
    const Samples smp = band_samples(luma, b, valid);
    const size_t N = smp.index.size();
    std::vector<float> vals(N * values.c);
    for (int k = 0; k < values.c; ++k)
        for (size_t j = 0; j < N; ++j) vals[k * N + j] = values.ch(k)[smp.index[j]];
    return profile_from_samples(vals.data(), values.c, smp, stat);
}

// Interpolate a (BANDS x C) profile at every pixel's brightness.
static Img per_pixel(const std::vector<float>& prof, int C, const Img& luma, const Bands& b) {
    Img out(luma.w, luma.h, C);
    const float* L = luma.ch(0);
    par_rows(luma.h, [&](int y) {
        for (size_t i = size_t(y) * luma.w, e = i + luma.w; i < e; ++i) {
            float x = std::clamp(L[i], b.centres[0], b.centres[BANDS - 1]);
            int hi = int(std::lower_bound(b.centres, b.centres + BANDS, x) - b.centres);
            hi = std::clamp(hi, 1, BANDS - 1);
            int lo = hi - 1;
            float t = (x - b.centres[lo]) / std::max(b.centres[hi] - b.centres[lo], 1e-9f);
            for (int k = 0; k < C; ++k)
                out.ch(k)[i] = prof[size_t(lo) * C + k] * (1 - t) + prof[size_t(hi) * C + k] * t;
        }
    });
    return out;
}

// ------------------------------------------------------------------ optical flow (lk_flow)

static Img lk_flow(const Img& a, const Img& b) {
    std::vector<Img> pa{a}, pb{b};
    const auto k1 = gauss(1.f);
    while (std::min(pa.back().w, pa.back().h) > 48) {
        pa.push_back(avg_pool(sep_blur(pa.back(), k1), 2));
        pb.push_back(avg_pool(sep_blur(pb.back(), k1), 2));
    }
    Img flow(pa.back().w, pa.back().h, 2, 0.f);
    const auto kw = gauss(FLOW_WINDOW), ks = gauss(FLOW_SMOOTH);
    for (int level = int(pa.size()) - 1; level >= 0; --level) {
        const Img& i0 = pa[level];
        const Img& i1 = pb[level];
        const int w = i0.w, h = i0.h;
        if (flow.w != w || flow.h != h) flow = resize_bilinear(flow, w, h, 2.f);
        Img i0x, i0y;
        grad(i0, i0x, i0y);
        for (int it = 0; it < FLOW_ITERS; ++it) {
            Img i1w = warp(i1, flow, nullptr);
            Img gx, gy;
            grad(i1w, gx, gy);
            Img prod(w, h, 5);
            par_rows(h, [&](int y) {
                for (size_t i = size_t(y) * w, e = i + w; i < e; ++i) {
                    float x_ = 0.5f * (gx.ch(0)[i] + i0x.ch(0)[i]);
                    float y_ = 0.5f * (gy.ch(0)[i] + i0y.ch(0)[i]);
                    float t_ = i1w.ch(0)[i] - i0.ch(0)[i];
                    prod.ch(0)[i] = x_ * x_;
                    prod.ch(1)[i] = x_ * y_;
                    prod.ch(2)[i] = y_ * y_;
                    prod.ch(3)[i] = x_ * t_;
                    prod.ch(4)[i] = y_ * t_;
                }
            });
            Img S = sep_blur(prod, kw);
            Img weighted(w, h, 2), conf(w, h, 1);
            par_rows(h, [&](int y) {
                for (size_t i = size_t(y) * w, e = i + w; i < e; ++i) {
                    float a11 = S.ch(0)[i] + 1e-4f, a12 = S.ch(1)[i], a22 = S.ch(2)[i] + 1e-4f;
                    float b1 = S.ch(3)[i], b2 = S.ch(4)[i];
                    float det = a11 * a22 - a12 * a12;
                    float du = std::clamp(-(a22 * b1 - a12 * b2) / det, -2.f, 2.f);
                    float dv = std::clamp(-(a11 * b2 - a12 * b1) / det, -2.f, 2.f);
                    float fx = flow.ch(0)[i] + du, fy = flow.ch(1)[i] + dv;
                    float c = std::max(0.f, det / (a11 + a22));
                    weighted.ch(0)[i] = fx * c;
                    weighted.ch(1)[i] = fy * c;
                    conf.ch(0)[i] = c;
                }
            });
            Img wb = sep_blur(weighted, ks), cb = sep_blur(conf, ks);
            par_rows(h, [&](int y) {
                for (size_t i = size_t(y) * w, e = i + w; i < e; ++i) {
                    float c = std::max(cb.ch(0)[i], 1e-12f);
                    flow.ch(0)[i] = wb.ch(0)[i] / c;
                    flow.ch(1)[i] = wb.ch(1)[i] / c;
                }
            });
        }
    }
    return flow;
}

// Brightness for the flow (see _Flow.luma): the reference's 0.1..99.9 % range to 0..1, ^(1/2.2),
// reduced by `scale`.
FlowLuma flow_setup(const Img& luma) {
    FlowLuma f;
    f.scale = 1;
    while (std::max(luma.w, luma.h) / f.scale > FLOW_MAX_SIDE) f.scale *= 2;
    // frames[i, ::4, ::4].mean(-1).flatten()[::step]
    std::vector<float> s;
    for (int y = 0; y < luma.h; y += 4)
        for (int x = 0; x < luma.w; x += 4) s.push_back(luma.ch(0)[size_t(y) * luma.w + x]);
    s.erase(std::remove_if(s.begin(), s.end(), [](float v) { return !std::isfinite(v); }), s.end());
    if (s.empty()) s.push_back(0.f);
    size_t step = std::max<size_t>(1, s.size() / 500000);
    std::vector<float> t;
    for (size_t i = 0; i < s.size(); i += step) t.push_back(s[i]);
    std::sort(t.begin(), t.end());
    f.lo = quantile_sorted(t, 0.001);
    f.hi = quantile_sorted(t, 0.999);
    return f;
}

static Img flow_luma(const Img& rgb, const FlowLuma& f) {
    Img y = mean_channels(rgb);
    const float range = std::max(f.hi - f.lo, 1e-6f);
    float* p = y.ch(0);
    par_rows(y.h, [&](int r) {
        for (size_t i = size_t(r) * y.w, e = i + y.w; i < e; ++i)
            p[i] = std::pow(std::clamp((p[i] - f.lo) / range, 0.f, 1.f), 1.f / 2.2f);
    });
    return f.scale > 1 ? avg_pool(y, f.scale) : y;
}

static Img full_flow(const Img& lref, const Img& lother, const FlowLuma& f, int w, int h) {
    Img fl = lk_flow(lref, lother);
    if (f.scale > 1) fl = resize_bilinear(fl, w, h, float(f.scale));
    return fl;
}

// ------------------------------------------------------------------ temporal stage

struct Temporal {
    Img fused, neff, sigma, noise;
    std::vector<std::pair<Img, Img>> nearest;  // the +-1 neighbours moved onto the frame, and where they fell inside
    std::vector<uint8_t> valid;
    bool has_noise = false;
};

static Temporal temporal(const Img& ref, const std::vector<Neighbour>& nb_in, int n_side, float tolerance,
                         const std::function<bool()>& cancelled) {
    const int w = ref.w, h = ref.h;
    Temporal T;
    // order as denoise.py: for d in 1..: (i - d, i + d)
    std::vector<Neighbour> nb;
    int reach = std::max(n_side, 1);
    for (int d = 1; d <= reach; ++d)
        for (int sgn : {-1, 1})
            for (const auto& n : nb_in)
                if (n.offset == sgn * d && n.rgb && n.rgb->w == w && n.rgb->h == h) { nb.push_back(n); break; }
    if (nb.empty()) {
        T.fused = ref;
        T.neff = Img(w, h, 1, 1.f);
        return T;
    }
    Img luma = mean_channels(ref);
    Bands bands = band_edges(luma);
    FlowLuma fs = flow_setup(luma);
    Img lref = flow_luma(ref, fs);
    struct W { int off; Img wj, inside, d2; };
    std::vector<W> warped;
    for (const auto& n : nb) {
        if (cancelled && cancelled()) return T;
        Img fl = full_flow(lref, flow_luma(*n.rgb, fs), fs, w, h);
        W x;
        x.off = n.offset;
        x.wj = warp_cubic(*n.rgb, fl, &x.inside);
        Img diff2(w, h, 3);
        for (int k = 0; k < 3; ++k) {
            const float *a = x.wj.ch(k), *b = ref.ch(k);
            float* o = diff2.ch(k);
            par_rows(h, [&](int y) {
                for (size_t i = size_t(y) * w, e = i + w; i < e; ++i) o[i] = (a[i] - b[i]) * (a[i] - b[i]);
            });
        }
        x.d2 = box(diff2, MATCH_BOX);
        warped.push_back(std::move(x));
    }
    // match: per band the median of d2 for the nearest neighbours, the smaller of the two
    std::vector<float> match;
    for (const auto& x : warped) {
        if (std::abs(x.off) != 1) continue;
        auto p = band_profile(x.d2, luma, bands, MEDIAN);
        if (match.empty()) match = p;
        else for (size_t i = 0; i < p.size(); ++i) match[i] = std::min(match[i], p[i]);
    }
    if (match.empty()) {  // no +-1 neighbour (should not happen): the closest one measures
        match = band_profile(warped[0].d2, luma, bands, MEDIAN);
    }
    Img match_px = per_pixel(match, 3, luma, bands);
    for (auto& v : match_px.v) v = std::max(v, 1e-12f);
    T.sigma = Img(w, h, 3);
    for (size_t i = 0; i < match_px.v.size(); ++i) T.sigma.v[i] = std::sqrt(match_px.v[i] / 2.f);

    Img acc = ref, wsum(w, h, 1, 1.f), wsq(w, h, 1, 1.f);
    Img noise(w, h, 3), nerr(w, h, 1, INF);
    bool have_noise = false;
    const float tol = std::max(tolerance, 1e-3f);
    const float r2 = 1.f / std::sqrt(2.f);
    for (const auto& x : warped) {
        const bool average = std::abs(x.off) <= n_side;
        const bool nearest = std::abs(x.off) == 1;
        par_rows(h, [&](int y) {
            for (size_t i = size_t(y) * w, e = i + w; i < e; ++i) {
                float err = (x.d2.ch(0)[i] / match_px.ch(0)[i] + x.d2.ch(1)[i] / match_px.ch(1)[i] +
                             x.d2.ch(2)[i] / match_px.ch(2)[i]) / 3.f;
                if (average) {
                    float ex = std::max(err - 1.f, 0.f) / (0.5f * tol);
                    float wt = std::exp(-ex * ex) * x.inside.ch(0)[i];
                    for (int k = 0; k < 3; ++k) acc.ch(k)[i] += x.wj.ch(k)[i] * wt;
                    wsum.ch(0)[i] += wt;
                    wsq.ch(0)[i] += wt * wt;
                }
                if (nearest) {
                    float ee = x.inside.ch(0)[i] > 0 ? err : INF;
                    if (!have_noise || ee < nerr.ch(0)[i]) {
                        for (int k = 0; k < 3; ++k) noise.ch(k)[i] = (ref.ch(k)[i] - x.wj.ch(k)[i]) * r2;
                        nerr.ch(0)[i] = ee;
                    }
                }
            }
        });
        if (nearest) have_noise = true;
    }
    T.fused = Img(w, h, 3);
    T.neff = Img(w, h, 1);
    par_rows(h, [&](int y) {
        for (size_t i = size_t(y) * w, e = i + w; i < e; ++i) {
            float s = wsum.ch(0)[i];
            for (int k = 0; k < 3; ++k) T.fused.ch(k)[i] = acc.ch(k)[i] / s;
            T.neff.ch(0)[i] = s * s / wsq.ch(0)[i];
        }
    });
    for (auto& x : warped)
        if (std::abs(x.off) == 1) T.nearest.emplace_back(std::move(x.wj), std::move(x.inside));
    if (have_noise) {
        T.noise = std::move(noise);
        T.valid.resize(size_t(w) * h);
        for (size_t i = 0; i < T.valid.size(); ++i) T.valid[i] = nerr.ch(0)[i] < 1.3f;
        T.has_noise = true;
    }
    return T;
}

// ------------------------------------------------------------------ spatial stage

// B3-spline smoothing with holes of 2^level, edges mirrored (reflect, or repeat when the image is too small).
static Img atrous_smooth(const Img& t, int level) {
    static const float B3[5] = {1 / 16.f, 4 / 16.f, 6 / 16.f, 4 / 16.f, 1 / 16.f};
    const int step = 1 << level, pad = 2 * step, w = t.w, h = t.h;
    const bool reflect = std::min(w, h) > pad;
    auto idx = [&](int i, int n) {
        if (reflect) {
            if (i < 0) return -i;
            if (i >= n) return 2 * (n - 1) - i;
            return i;
        }
        return std::clamp(i, 0, n - 1);
    };
    Img tmp(w, h, t.c), out(w, h, t.c);
    for (int k = 0; k < t.c; ++k) {
        const float* s = t.ch(k);
        float* m = tmp.ch(k);
        // dim 2 (rows) first, as _atrous_smooth
        par_rows(h, [&](int y) {
            float* o = m + size_t(y) * w;
            std::fill(o, o + w, 0.f);
            for (int j = 0; j < 5; ++j) {
                const float* row = s + size_t(idx(y + (j - 2) * step, h)) * w;
                for (int x = 0; x < w; ++x) o[x] += B3[j] * row[x];
            }
        });
        float* d = out.ch(k);
        par_rows(h, [&](int y) {
            const float* row = m + size_t(y) * w;
            float* o = d + size_t(y) * w;
            for (int x = 0; x < w; ++x) {
                float acc = 0;
                for (int j = 0; j < 5; ++j) acc += B3[j] * row[idx(x + (j - 2) * step, w)];
                o[x] = acc;
            }
        });
    }
    return out;
}

static Img sub(const Img& a, const Img& b) {
    Img o(a.w, a.h, a.c);
    for (size_t i = 0; i < o.v.size(); ++i) o.v[i] = a.v[i] - b.v[i];
    return o;
}

static Img sq(const Img& a) {
    Img o(a.w, a.h, a.c);
    for (size_t i = 0; i < o.v.size(); ++i) o.v[i] = a.v[i] * a.v[i];
    return o;
}

// Detail recovery and sharpening, final pass, brightness (opponent channel 0) only. See denoise.py.
struct Look {
    float detail = 0, sharpen = 0, size = 1;
    const Img* obs = nullptr;   // K planes: the raw frame's and its nearest neighbours' brightness
    const Img* seen = nullptr;  // K planes: 1 where that frame has the pixel
};

static Img channel(const Img& t, int k) {
    Img o(t.w, t.h, 1);
    std::copy(t.ch(k), t.ch(k) + t.plane(), o.v.begin());
    return o;
}

// Returns the filtered image; with a look that sharpens, `plain` gets the brightness without the sharpening.
static Img wavelet_pass(const Img& opp, const Img* pilot, const Img& luma, const Bands& bands,
                        const std::vector<std::vector<float>>& profiles, const float gains[3], const Img* left,
                        const Look* look = nullptr, Img* plain = nullptr) {
    const int w = opp.w, h = opp.h;
    Img cur = opp, pcur;
    if (pilot) pcur = *pilot;
    Img result(w, h, 3, 0.f);
    Img obs;
    std::vector<std::pair<int, int>> pairs;
    if (look && look->obs) {
        obs = *look->obs;
        for (int a = 0; a < obs.c; ++a)
            for (int b = a + 1; b < obs.c; ++b) pairs.emplace_back(a, b);
    }
    const bool sharpening = look && look->sharpen > 0 && plain;
    if (sharpening) *plain = Img(w, h, 1, 0.f);
    for (int level = 0; level < SCALES; ++level) {
        Img smooth = atrous_smooth(cur, level);
        Img detail = sub(cur, smooth);
        Img sig = per_pixel(profiles[level], 3, luma, bands);
        Img energy;
        Img pdetail;
        if (pilot) {
            Img psmooth = atrous_smooth(pcur, level);
            pdetail = sub(pcur, psmooth);
            energy = box(sq(pdetail), 1);
            pcur = std::move(psmooth);
        } else {
            energy = box(sq(detail), 1);
        }
        // the look's planes for this scale
        Img fe, J, P, PW;
        if (look && look->detail > 0) {
            Img d0 = channel(detail, 0);
            fe = box(sq(d0), 1);
            Img gx, gy;
            grad(d0, gx, gy);
            J = Img(w, h, 3);
            for (size_t i = 0; i < d0.plane(); ++i) {
                J.ch(0)[i] = gx.v[i] * gx.v[i];
                J.ch(1)[i] = gx.v[i] * gy.v[i];
                J.ch(2)[i] = gy.v[i] * gy.v[i];
            }
            const auto kl = gauss(1.5f * float(1 << level));
            J = sep_blur(J, kl);
            if (!obs.v.empty()) {
                Img osmooth = atrous_smooth(obs, level);
                Img od = sub(obs, osmooth);
                obs = std::move(osmooth);
                Img pr(w, h, 2, 0.f);
                const Img& sn = *look->seen;
                par_rows(h, [&](int y) {
                    for (size_t i = size_t(y) * w, e = i + w; i < e; ++i) {
                        float p = 0, q = 0;
                        for (auto [a, b] : pairs) {
                            float s2 = sn.ch(a)[i] * sn.ch(b)[i];
                            p += od.ch(a)[i] * od.ch(b)[i] * s2;
                            q += s2;
                        }
                        pr.ch(0)[i] = p;
                        pr.ch(1)[i] = q;
                    }
                });
                P = sep_blur(pr, kl);
            }
        }
        const float sw = look ? sharpen_weight(look->size, level) : 0.f;
        par_rows(h, [&](int y) {
            for (size_t i = size_t(y) * w, e = i + w; i < e; ++i) {
                float l = left ? left->ch(0)[i] : 1.f;
                float keeps[3];
                for (int k = 0; k < 3; ++k) {
                    float s = sig.ch(k)[i] * l * gains[k];
                    // the box filter's running sums can leave a squared value a hair below 0
                    float np = s * s, en = std::max(energy.ch(k)[i], 0.f);
                    keeps[k] = pilot ? en / std::max(en + np, 1e-20f)
                                     : std::clamp((en - np) / std::max(en, 1e-20f), 0.f, 1.f);
                }
                if (look) {
                    float k0 = keeps[0];
                    const float ln = sig.ch(0)[i] * l, np0 = (ln * gains[0]) * (ln * gains[0]);
                    if (look->detail > 0) {
                        float f = std::max(fe.ch(0)[i], 0.f);
                        float stands = std::clamp((f - np0) / std::max(f, 1e-20f), 0.f, 1.f);
                        float a = J.ch(0)[i], b = J.ch(1)[i], c = J.ch(2)[i];
                        float coh = std::clamp(((a - c) * (a - c) + 4 * b * b) / std::max((a + c) * (a + c), 1e-30f), 0.f, 1.f);
                        float sure = std::clamp((coh - COH_LO) / (COH_HI - COH_LO), 0.f, 1.f) * stands;
                        if (!P.v.empty()) {
                            float pw = P.ch(1)[i];
                            float picture = pw > 0.25f ? P.ch(0)[i] / std::max(pw, 1e-3f) : 0.f;
                            float s0 = sig.ch(0)[i];
                            float held = std::max(picture - AGREE_FLOOR * s0 * s0, 0.f);
                            sure = std::max(sure, held / std::max(held + np0, 1e-20f));
                        }
                        k0 += look->detail * sure * (1 - k0);
                    }
                    if (sharpening) plain->ch(0)[i] += detail.ch(0)[i] * k0;
                    if (look->sharpen > 0 && sw > 0.01f) {
                        float pe = std::max(energy.ch(0)[i], 0.f);
                        float snr = pe / std::max(pe + SHARPEN_SNR * ln * ln, 1e-20f);
                        k0 *= 1 + look->sharpen * sw * snr;
                    }
                    keeps[0] = k0;
                }
                for (int k = 0; k < 3; ++k) result.ch(k)[i] += detail.ch(k)[i] * keeps[k];
            }
        });
        cur = std::move(smooth);
    }
    for (size_t i = 0; i < result.v.size(); ++i) result.v[i] += cur.v[i];
    if (sharpening)
        for (size_t i = 0; i < plain->v.size(); ++i) plain->v[i] += cur.v[i];
    return result;
}

// Sharpened brightness (opp channel 0) held within plain's neighbourhood range, widened by halo of it.
static void limit_halos(Img& opp, const Img& plain, float halo, float size) {
    const int r = halo_radius(size), w = plain.w, h = plain.h;
    auto filt = [&](const Img& t, bool mx) {
        Img a(w, h, 1), o(w, h, 1);
        par_rows(h, [&](int y) {
            const float* row = t.ch(0) + size_t(y) * w;
            for (int x = 0; x < w; ++x) {
                float m = row[x];
                for (int d = -r; d <= r; ++d) {
                    float v = row[std::clamp(x + d, 0, w - 1)];
                    m = mx ? std::max(m, v) : std::min(m, v);
                }
                a.ch(0)[size_t(y) * w + x] = m;
            }
        });
        par_rows(h, [&](int y) {
            for (int x = 0; x < w; ++x) {
                float m = a.ch(0)[size_t(y) * w + x];
                for (int d = -r; d <= r; ++d) {
                    float v = a.ch(0)[size_t(std::clamp(y + d, 0, h - 1)) * w + x];
                    m = mx ? std::max(m, v) : std::min(m, v);
                }
                o.ch(0)[size_t(y) * w + x] = m;
            }
        });
        return o;
    };
    Img hi = filt(plain, true), lo = filt(plain, false);
    float* v = opp.ch(0);
    for (size_t i = 0; i < plain.plane(); ++i) {
        float room = (hi.v[i] - lo.v[i]) * halo;
        v[i] = std::min(std::max(v[i], lo.v[i] - room), hi.v[i] + room);
    }
}

static Img spatial(const Img& opp, const Img& luma, const Img& neff, float amount, float chroma,
                   const Img* noise, const std::vector<uint8_t>* valid, const Params& p, const Img* obs,
                   const Img* seen) {
    if (amount <= 0 && p.sharpen <= 0) return opp;
    amount = std::max(amount, 0.f);
    Bands bands = band_edges(luma);
    const float gains[3] = {amount, amount * chroma, amount * chroma};
    Img left;
    if (noise) {
        left = Img(neff.w, neff.h, 1);
        for (size_t i = 0; i < left.v.size(); ++i) left.v[i] = 1.f / std::sqrt(std::max(neff.v[i], 1.f));
    }
    std::vector<std::vector<float>> profiles;
    if (noise) {
        Img ncur = *noise;
        for (int level = 0; level < SCALES; ++level) {
            Img ns = atrous_smooth(ncur, level);
            profiles.push_back(band_profile(sub(ncur, ns), luma, bands, MAD, valid));
            ncur = std::move(ns);
        }
    } else {
        Img fine = sub(opp, atrous_smooth(opp, 0));
        auto low = band_profile(box(sq(fine), 1), luma, bands, LOW);
        std::vector<float> white(low.size());
        for (size_t i = 0; i < low.size(); ++i) white[i] = std::sqrt(low[i] / QUIET_RATIO) / WHITE_SCALE[0];
        for (int level = 0; level < SCALES; ++level) {
            std::vector<float> p(white);
            for (auto& x : p) x *= WHITE_SCALE[level];
            profiles.push_back(p);
        }
    }
    Img pilot = wavelet_pass(opp, nullptr, luma, bands, profiles, gains, noise ? &left : nullptr);
    if (p.detail <= 0 && p.sharpen <= 0)
        return wavelet_pass(opp, &pilot, luma, bands, profiles, gains, noise ? &left : nullptr);
    Look look;
    look.detail = p.detail;
    look.sharpen = p.sharpen;
    look.size = p.sharpen_size;
    if (noise && obs) {
        look.obs = obs;
        look.seen = seen;
    }
    Img plain;
    Img out = wavelet_pass(opp, &pilot, luma, bands, profiles, gains, noise ? &left : nullptr, &look, &plain);
    if (p.sharpen > 0) limit_halos(out, plain, p.halo, p.sharpen_size);
    return out;
}

// ------------------------------------------------------------------ black clipping

static void unclip_blacks(Img& v, const Img& sigma, float strength) {
    const float inv_sqrt2pi = 0.3989422804f;
    par_rows(v.h, [&](int y) {
        for (int k = 0; k < 3; ++k)
            for (size_t i = size_t(y) * v.w, e = i + v.w; i < e; ++i) {
                // no solution for values <= 0 (Newton runs off): below UNCLIP_FLOOR * s a value is lowered as
                // much as one at that floor
                float s = std::max(sigma.ch(k)[i], 1e-6f), val = v.ch(k)[i];
                const float u = std::max(val, UNCLIP_FLOOR * s);
                float m = u;
                for (int it = 0; it < 8; ++it) {
                    float z = m / s;
                    float Phi = 0.5f * (1 + std::erf(z / 1.41421356f));
                    float phi = std::exp(-0.5f * z * z) * inv_sqrt2pi;
                    float f = m * Phi + s * phi - u;
                    m -= f / std::max(Phi, 1e-3f);
                }
                m = std::min(m, u) - (u - val);
                v.ch(k)[i] = val + (m - val) * strength;
            }
    });
}

// ------------------------------------------------------------------ entry

Img denoise_cpu(const Img& ref, const std::vector<Neighbour>& neighbours, const Params& p,
                const std::function<bool()>& cancelled) {
    const int n_side = std::max(0, p.frames);
    Temporal T = temporal(ref, neighbours, n_side, p.motion_tolerance, cancelled);
    timing::mark("temporal");
    if (cancelled && cancelled()) return ref;
    Img luma = mean_channels(ref);
    bool use_noise = T.has_noise;
    if (use_noise) {
        size_t good = 0;
        for (auto v : T.valid) good += v;
        if (double(good) / double(T.valid.size()) < 0.05) use_noise = false;
    }
    Img noise_opp;
    if (use_noise) noise_opp = to_opp(T.noise);
    Img obs, seen;  // brightness of the raw frame and its nearest neighbours, for detail recovery
    if (p.detail > 0 && !T.nearest.empty()) {
        const int K = 1 + int(T.nearest.size());
        obs = Img(ref.w, ref.h, K);
        seen = Img(ref.w, ref.h, K, 1.f);
        auto bright = [&](const Img& rgb, int k) {
            Img o = to_opp(rgb);
            std::copy(o.ch(0), o.ch(0) + o.plane(), obs.ch(k));
        };
        bright(ref, 0);
        for (int k = 1; k < K; ++k) {
            bright(T.nearest[k - 1].first, k);
            std::copy(T.nearest[k - 1].second.v.begin(), T.nearest[k - 1].second.v.end(), seen.ch(k));
        }
    }
    Img clean = from_opp(spatial(to_opp(T.fused), luma, T.neff, p.amount, p.chroma,
                                 use_noise ? &noise_opp : nullptr, use_noise ? &T.valid : nullptr, p,
                                 obs.v.empty() ? nullptr : &obs, obs.v.empty() ? nullptr : &seen));
    if (p.shadow_lift > 0) {
        Img sigma = T.sigma;
        if (sigma.v.empty()) {  // a single still: the finest scale's spread stands in for the raw noise
            Bands bands = band_edges(luma);
            Img fine = sub(ref, box(ref, 1));
            auto prof = band_profile(fine, luma, bands, MAD);
            sigma = per_pixel(prof, 3, luma, bands);
            for (auto& x : sigma.v) x *= 1.06f;
        }
        unclip_blacks(clean, sigma, p.shadow_lift);
    }
    timing::mark("spatial");
    return clean;
}

void parallel_rows(int rows, const std::function<void(int, int)>& f) { pool().run(rows, f); }

namespace {
template <class T>
inline float to_float(T v);
template <> inline float to_float(uint8_t v) { return v / 255.f; }
template <> inline float to_float(uint16_t v) { return v / 65535.f; }
template <> inline float to_float(float v) { return v; }

// NaN / Inf in a plate (CG renders, broken pixels) would spread through the averaging and the filters to
// the whole frame: they come in as 0, so they only touch their neighbourhood (the pixel itself keeps its
// value: the plugin mixes the result over the plate). Finite values are untouched.
inline float finite_or(float v) { return std::isfinite(v) ? v : 0.f; }

inline float half_bits_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {  // subnormal: normalise
            int e = -1;
            uint32_t m = man;
            do { m <<= 1; ++e; } while (!(m & 0x400));
            bits = sign | uint32_t(127 - 15 - e) << 23 | (m & 0x3ff) << 13;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | man << 13;
    } else {
        bits = sign | (exp + 127 - 15) << 23 | man << 13;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

template <class T, class Cv>
void unpack_rows(const HostImage& im, Img& out, Cv cv) {
    const int nc = im.nc;
    parallel_rows(im.h, [&](int b, int e) {
        for (int y = b; y < e; ++y) {
            const T* row = reinterpret_cast<const T*>(im.row(y));
            const size_t o = size_t(y) * im.w;
            for (int k = 0; k < 3; ++k) {
                float* d = out.ch(k) + o;
                const int ck = nc >= 3 ? k + im.red : 0;
                for (int x = 0; x < im.w; ++x) d[x] = cv(row[size_t(x) * nc + ck]);
            }
        }
    });
}
}  // namespace

Img to_img(const HostImage& im) {
    Img out(im.w, im.h, 3);
    switch (im.depth) {
        case Depth::U8: unpack_rows<uint8_t>(im, out, [](uint8_t v) { return to_float(v); }); break;
        case Depth::U16: unpack_rows<uint16_t>(im, out, [](uint16_t v) { return to_float(v); }); break;
        case Depth::Half: unpack_rows<uint16_t>(im, out, [](uint16_t v) { return finite_or(half_bits_to_float(v)); }); break;
        case Depth::Float: unpack_rows<float>(im, out, [](float v) { return finite_or(v); }); break;
        case Depth::U15: unpack_rows<uint16_t>(im, out, [](uint16_t v) { return v / 32768.f; }); break;
    }
    return out;
}

uint64_t content_hash(const HostImage& im) {
    // each row hashed on its own (four lanes of 64-bit words), the rows combined by position
    const size_t rb = size_t(im.w) * im.pixel_bytes();
    const uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full;
    auto mix = [](uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull;
        return x ^ (x >> 33);
    };
    std::vector<uint64_t> rows(size_t(std::max(im.h, 0)));
    parallel_rows(im.h, [&](int b, int e) {
        for (int y = b; y < e; ++y) {
            const unsigned char* r = im.row(y);
            uint64_t a[4] = {P1, P2, P1 ^ P2, P1 + P2};
            size_t i = 0;
            for (; i + 32 <= rb; i += 32)
                for (int l = 0; l < 4; ++l) {
                    uint64_t v;
                    std::memcpy(&v, r + i + 8 * l, 8);
                    a[l] = (a[l] ^ v) * P1;
                    a[l] = (a[l] << 31) | (a[l] >> 33);
                }
            uint64_t t = 0;
            for (; i < rb; ++i) t = (t ^ r[i]) * P2;
            rows[y] = mix(a[0] ^ mix(a[1] ^ mix(a[2] ^ mix(a[3] ^ t))));
        }
    });
    uint64_t hsh = mix(uint64_t(im.w) * P1 ^ uint64_t(im.h) * P2 ^ uint64_t(im.nc) << 8 ^ uint64_t(im.red) << 16 ^ uint64_t(im.depth));
    for (size_t y = 0; y < rows.size(); ++y) hsh += mix(rows[y] ^ (y * P1));
    return mix(hsh);
}

// GPU when there is one (FLOMFY_DENOISE_CPU=1 forces the CPU), else the CPU.
Img denoise(const HostImage& ref, const std::vector<Frame>& neighbours, const Params& p,
            const std::function<bool()>& cancelled, FrameCache* cache) {
    const char* force = std::getenv("FLOMFY_DENOISE_CPU");
    if (!(force && *force && *force != '0')) {
        Img out;
        std::string err;
        if (denoise_gpu(ref, neighbours, p, cancelled, out, &err, cache)) {
            timing::note("gpu");
            return out;
        }
        timing::note("cpu (" + err + ")");
    } else {
        timing::note("cpu (forced)");
    }
    Img ref_img = to_img(ref);
    std::vector<Img> planes;
    planes.reserve(neighbours.size());
    for (const auto& n : neighbours) planes.push_back(to_img(n.img));
    std::vector<Neighbour> nb;
    for (size_t i = 0; i < neighbours.size(); ++i) nb.push_back({neighbours[i].offset, &planes[i]});
    timing::mark("convert");
    return denoise_cpu(ref_img, nb, p, cancelled);
}

}  // namespace fd
