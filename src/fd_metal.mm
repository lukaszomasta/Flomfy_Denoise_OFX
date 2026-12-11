// Flomfy Denoise, Metal path (macOS). The same steps as fd_cuda.cu, line for line where it can be: keep the two
// in step. The kernels (fd_metal.metal) are built into the plugin as text and compiled the first time the GPU
// is used, with fast math off: no Metal compiler is needed to build the plugin, only the Metal framework.
//
// Apple GPUs share memory with the CPU: buffers are MTLStorageModeShared, frames are copied straight into
// them and results read straight out. The work goes into one command buffer, in order (a serial compute
// encoder), until the host needs a result (sync()). Planes come from a pool of buffers, reused as they are
// released, as cudaMallocAsync / cudaFreeAsync do: the GPU runs the work in order, so a buffer handed out again
// is only written after the work queued before has read it. Buffers the CPU writes into are never pooled.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "fd_internal.h"
#include "fd_timing.h"

#if !__has_feature(objc_arc)
#error "fd_metal.mm needs ARC (-fobjc-arc)"
#endif

namespace fd {
extern const char* const metal_source;  // fd_metal.metal (generated: fd_metal_source.cpp)

namespace {

// ------------------------------------------------------------------ device, kernels, command buffer

struct Gpu {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    std::map<std::string, id<MTLComputePipelineState>> kernels;
    id<MTLBuffer> dummy = nil;  // bound where CUDA passes a null pointer
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    bool tried = false;
    std::string error;
};
Gpu G;
std::mutex init_mutex;

std::string num(float v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.9g", double(v));
    std::string s(b);
    if (s.find_first_of(".en") == std::string::npos) s += ".0";
    return s + "f";
}

bool init(std::string* err) {
    std::lock_guard<std::mutex> lock(init_mutex);
    if (G.tried) {
        if (!G.queue && err) *err = G.error;
        return G.queue != nil;
    }
    G.tried = true;
    @autoreleasepool {
        id<MTLDevice> dev = nil;
        if (const char* pick = std::getenv("FLOMFY_DENOISE_GPU")) {
            NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
            const int n = std::atoi(pick);
            if (n >= 0 && NSUInteger(n) < all.count) dev = all[NSUInteger(n)];
        }
        if (!dev) dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            G.error = "no Metal device";
            if (err) *err = G.error;
            return false;
        }
        // the constants the kernels share with the CPU path (fd_internal.h)
        // (BANDS sizes arrays: a macro, so it is a constant expression in every Metal version)
        std::string src = "#define BANDS " + std::to_string(BANDS) + "\n";
        src += "constant float CUBIC_A = " + num(CUBIC_A) + ";\n";
        src += "constant float AGREE_FLOOR = " + num(AGREE_FLOOR) + ";\n";
        src += "constant float COH_LO = " + num(COH_LO) + ";\n";
        src += "constant float COH_HI = " + num(COH_HI) + ";\n";
        src += "constant float SHARPEN_SNR = " + num(SHARPEN_SNR) + ";\n";
        src += "constant float UNCLIP_FLOOR = " + num(UNCLIP_FLOOR) + ";\n";
        src += metal_source;
        MTLCompileOptions* opt = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            opt.mathMode = MTLMathModeSafe;
            opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opt.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError* e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opt
                                                 error:&e];
        if (!lib) {
            G.error = std::string("Metal kernels: ") + (e ? e.localizedDescription.UTF8String : "do not compile");
            if (err) *err = G.error;
            return false;
        }
        for (NSString* name in lib.functionNames) {
            id<MTLFunction> f = [lib newFunctionWithName:name];
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:f error:&e];
            if (!ps) {
                G.error = std::string("Metal kernel ") + name.UTF8String + ": " +
                          (e ? e.localizedDescription.UTF8String : "no pipeline");
                if (err) *err = G.error;
                return false;
            }
            G.kernels[name.UTF8String] = ps;
        }
        G.dummy = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        G.dev = dev;
        G.queue = [dev newCommandQueue];
        if (!G.queue) {
            G.error = "no Metal command queue";
            if (err) *err = G.error;
            return false;
        }
    }
    return true;
}

id<MTLComputeCommandEncoder> encoder() {
    if (!G.cb) G.cb = [G.queue commandBuffer];
    if (!G.enc) G.enc = [G.cb computeCommandEncoder];
    return G.enc;
}

// run what is queued and wait for it
void sync() {
    if (!G.cb) return;
    if (G.enc) [G.enc endEncoding];
    G.enc = nil;
    id<MTLCommandBuffer> cb = G.cb;
    G.cb = nil;
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError)
        throw std::runtime_error(std::string("Metal: ") +
                                 (cb.error ? cb.error.localizedDescription.UTF8String : "the GPU work failed"));
}

// after a failure: drop what is queued
void abandon() {
    if (G.enc) [G.enc endEncoding];
    G.enc = nil;
    G.cb = nil;
}

// timing (FLOMFY_DENOISE_TIMING): the GPU work queued so far is waited for, then the stage is marked
void tmark(const char* stage) {
    if (!timing::active()) return;
    sync();
    timing::mark(stage);
}

// ------------------------------------------------------------------ buffers

bool pooling = false;  // during a render: released planes are kept for reuse
std::unordered_map<size_t, std::vector<id<MTLBuffer>>> pool;

id<MTLBuffer> fresh(size_t n) {
    id<MTLBuffer> b = [G.dev newBufferWithLength:std::max<size_t>(n, 16) options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("out of GPU memory");
    return b;
}
id<MTLBuffer> take(size_t n) {
    auto it = pool.find(n);
    if (it != pool.end() && !it->second.empty()) {
        id<MTLBuffer> b = it->second.back();
        it->second.pop_back();
        return b;
    }
    return fresh(n);
}
void give(id<MTLBuffer> b, size_t n) {
    if (pooling) pool[n].push_back(b);
}

// float planes on the GPU
struct D {
    int w = 0, h = 0, c = 0;
    id<MTLBuffer> b = nil;
    D() = default;
    D(int w_, int h_, int c_) : w(w_), h(h_), c(c_) { b = take(bytes()); }
    D(const D&) = delete;
    D& operator=(const D&) = delete;
    D(D&& o) noexcept { *this = std::move(o); }
    D& operator=(D&& o) noexcept {
        if (this != &o) {
            release();
            w = o.w; h = o.h; c = o.c; b = o.b;
            o.b = nil;
        }
        return *this;
    }
    ~D() { release(); }
    void release() {
        if (b) give(b, bytes());
        b = nil;
    }
    size_t plane() const { return size_t(w) * h; }
    size_t bytes() const { return plane() * c * sizeof(float); }
};

// raw bytes the CPU writes (never pooled)
struct DB {
    id<MTLBuffer> b = nil;
    size_t n = 0;
    DB() = default;
    explicit DB(size_t n_) : n(n_) {
        if (n) b = fresh(n);
    }
};

// a buffer at an offset: plane k of a D, or an optional one (null: the dummy)
struct Ref {
    id<MTLBuffer> b;
    size_t off;
};
Ref plane_of(const D& d, int k) { return {d.b, d.plane() * size_t(k) * sizeof(float)}; }

Img download(const D& d) {
    sync();
    Img img(d.w, d.h, d.c);
    std::memcpy(img.v.data(), d.b.contents, d.bytes());
    return img;
}

// ------------------------------------------------------------------ launching

struct Kern {
    int r;
    float k[64];
};
struct Prof {
    float centres[BANDS];
    float p[BANDS * 3];
    int C;
};

void bind(id<MTLComputeCommandEncoder> e, int i, const D& d) { [e setBuffer:(d.b ? d.b : G.dummy) offset:0 atIndex:i]; }
void bind(id<MTLComputeCommandEncoder> e, int i, const DB& d) { [e setBuffer:(d.b ? d.b : G.dummy) offset:0 atIndex:i]; }
void bind(id<MTLComputeCommandEncoder> e, int i, const Ref& r) {
    [e setBuffer:(r.b ? r.b : G.dummy) offset:(r.b ? r.off : 0) atIndex:i];
}
void bind(id<MTLComputeCommandEncoder> e, int i, int v) { [e setBytes:&v length:sizeof v atIndex:i]; }
void bind(id<MTLComputeCommandEncoder> e, int i, unsigned v) { [e setBytes:&v length:sizeof v atIndex:i]; }
void bind(id<MTLComputeCommandEncoder> e, int i, float v) { [e setBytes:&v length:sizeof v atIndex:i]; }
void bind(id<MTLComputeCommandEncoder> e, int i, const Kern& v) { [e setBytes:&v length:sizeof v atIndex:i]; }
void bind(id<MTLComputeCommandEncoder> e, int i, const Prof& v) { [e setBytes:&v length:sizeof v atIndex:i]; }

id<MTLComputePipelineState> kernel_named(const char* name) {
    auto it = G.kernels.find(name);
    if (it == G.kernels.end()) throw std::runtime_error(std::string("no Metal kernel ") + name);
    return it->second;
}

// a w x h (x z planes) kernel, as LAUNCH in fd_cuda.cu
template <class... A>
void launch(const char* name, int w, int h, int z, const A&... a) {
    if (w <= 0 || h <= 0 || z <= 0) return;
    id<MTLComputePipelineState> ps = kernel_named(name);
    id<MTLComputeCommandEncoder> e = encoder();
    [e setComputePipelineState:ps];
    int i = 0;
    (bind(e, i++, a), ...);
    const NSUInteger th = std::max<NSUInteger>(1, std::min<NSUInteger>(8, ps.maxTotalThreadsPerThreadgroup / 32));
    [e dispatchThreads:MTLSizeMake(NSUInteger(w), NSUInteger(h), NSUInteger(z))
        threadsPerThreadgroup:MTLSizeMake(32, th, 1)];
}

// n threads in a row; the arguments as given
template <class... A>
void launch_n(const char* name, size_t n, const A&... a) {
    if (!n) return;
    if (n > 0xffffffffu) throw std::runtime_error("image too large");
    id<MTLComputePipelineState> ps = kernel_named(name);
    id<MTLComputeCommandEncoder> e = encoder();
    [e setComputePipelineState:ps];
    int i = 0;
    (bind(e, i++, a), ...);
    [e dispatchThreads:MTLSizeMake(n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256, ps.maxTotalThreadsPerThreadgroup), 1, 1)];
}
// as LAUNCH1D: the element count last
template <class... A>
void launch1(const char* name, size_t n, const A&... a) {
    launch_n(name, n, a..., unsigned(n));
}

// ------------------------------------------------------------------ host wrappers (as fd_cuda.cu)

Prof make_prof(const std::vector<float>& prof, int C, const Bands& b) {
    Prof P;
    std::memset(&P, 0, sizeof P);
    for (int k = 0; k < BANDS; ++k) P.centres[k] = b.centres[k];
    for (size_t k = 0; k < prof.size() && k < size_t(BANDS * 3); ++k) P.p[k] = prof[k];
    P.C = C;
    return P;
}

Kern kern(const std::vector<float>& k) {
    Kern K;
    std::memset(&K, 0, sizeof K);
    K.r = int(k.size() - 1) / 2;
    if (k.size() > 64) throw std::runtime_error("kernel too wide");
    for (size_t i = 0; i < k.size(); ++i) K.k[i] = k[i];
    return K;
}

D box(const D& t, int r) {
    D tmp(t.w, t.h, t.c), out(t.w, t.h, t.c);
    launch("k_box_h", t.w, t.h, t.c, t, tmp, t.w, t.h, r);
    launch("k_box_v", t.w, t.h, t.c, tmp, out, t.w, t.h, r);
    return out;
}

D sep_blur(const D& t, const Kern& K) {
    D tmp(t.w, t.h, t.c), out(t.w, t.h, t.c);
    launch("k_sep_h", t.w, t.h, t.c, t, tmp, t.w, t.h, K);
    launch("k_sep_v", t.w, t.h, t.c, tmp, out, t.w, t.h, K);
    return out;
}

D avg_pool(const D& t, int s) {
    D out(t.w / s, t.h / s, t.c);
    launch("k_avgpool", out.w, out.h, t.c, t, out, t.w, t.h, out.w, out.h, s);
    return out;
}

D resize(const D& t, int w, int h, float mul) {
    D out(w, h, t.c);
    launch("k_resize", w, h, t.c, t, out, t.w, t.h, w, h, mul);
    return out;
}

D warp(const D& img, const D& flow, D* inside) {
    D out(img.w, img.h, img.c);
    if (inside) *inside = D(img.w, img.h, 1);
    launch("k_warp", img.w, img.h, 1, img, flow, out, inside ? Ref{inside->b, 0} : Ref{nil, 0}, img.w, img.h, img.c,
           inside ? 1 : 0);
    return out;
}

D warp_cubic(const D& img, const D& flow, D* inside) {
    D out(img.w, img.h, img.c);
    if (inside) *inside = D(img.w, img.h, 1);
    launch("k_warp_cubic", img.w, img.h, 1, img, flow, out, inside ? Ref{inside->b, 0} : Ref{nil, 0}, img.w, img.h,
           img.c, inside ? 1 : 0);
    return out;
}

// A host picture's bytes on the GPU, rows in memory order (see k_unpack).
struct RawFrame {
    DB bytes;
    size_t pitch = 0;
    int w = 0, h = 0, nc = 0, red = 0, depth = 0, flip = 0;
};

// three of nc values of each pixel, from `red` on (RGBA / ARGB to RGB)
template <class T>
void copy_rgb(const unsigned char* src, unsigned char* dst, int w, int nc, int red) {
    const T* s = reinterpret_cast<const T*>(src) + red;
    T* d = reinterpret_cast<T*>(dst);
    for (int x = 0; x < w; ++x) {
        d[3 * x] = s[size_t(x) * nc];
        d[3 * x + 1] = s[size_t(x) * nc + 1];
        d[3 * x + 2] = s[size_t(x) * nc + 2];
    }
}

// straight into GPU-visible memory (unified memory: no staging, no copy on the GPU side)
RawFrame upload_raw(const HostImage& im) {
    RawFrame r;
    r.w = im.w; r.h = im.h; r.depth = int(im.depth);
    const int bpc = depth_bytes(im.depth);
    const int nco = im.nc >= 3 ? 3 : im.nc;  // alpha is not uploaded
    const size_t rb = size_t(im.w) * nco * bpc;
    const size_t step = size_t(im.row_bytes < 0 ? -im.row_bytes : im.row_bytes);
    const unsigned char* base = im.row_bytes >= 0 ? im.stored_row(0) : im.stored_row(im.h - 1);
    r.flip = int(im.bottom_up) ^ int(im.row_bytes < 0);
    r.nc = nco;
    r.pitch = rb;
    r.bytes = DB(rb * im.h);
    unsigned char* dst0 = static_cast<unsigned char*>(r.bytes.b.contents);
    parallel_rows(im.h, [&](int b, int e) {
        for (int m = b; m < e; ++m) {
            const unsigned char* src = base + size_t(m) * step;
            unsigned char* dst = dst0 + size_t(m) * rb;
            if (nco == im.nc) std::memcpy(dst, src, rb);
            else if (bpc == 1) copy_rgb<uint8_t>(src, dst, im.w, im.nc, im.red);
            else if (bpc == 2) copy_rgb<uint16_t>(src, dst, im.w, im.nc, im.red);
            else copy_rgb<uint32_t>(src, dst, im.w, im.nc, im.red);
        }
    });
    return r;
}

D unpack(const RawFrame& r) {
    D out(r.w, r.h, 3);
    launch("k_unpack", r.w, r.h, 1, r.bytes, unsigned(r.pitch), r.depth, r.nc, r.red, r.flip, out, r.w, r.h);
    return out;
}

D upload_host(const HostImage& im) { return unpack(upload_raw(im)); }

// The statistics' sample pixels, on the GPU too.
struct GSamples {
    Samples s;
    DB idx;
};

GSamples gsamples(const Img& luma_h, const Bands& b, const std::vector<uint8_t>* valid) {
    GSamples g;
    g.s = band_samples(luma_h, b, valid);
    g.idx = DB(g.s.index.size() * sizeof(uint32_t));
    if (g.idx.n) std::memcpy(g.idx.b.contents, g.s.index.data(), g.idx.n);
    return g;
}

// band_profile, with only the sampled values read back
std::vector<float> profile(const D& values, const GSamples& g, Stat stat) {
    const size_t N = g.s.index.size();
    std::vector<float> vals(N * values.c);
    if (N) {
        D out(int(N), 1, values.c);
        launch_n("k_gather", N, values, unsigned(values.plane()), values.c, g.idx, unsigned(N), out);
        sync();
        std::memcpy(vals.data(), out.b.contents, vals.size() * sizeof(float));
    }
    return profile_from_samples(vals.data(), values.c, g.s, stat);
}

D mean(const D& t) {
    D out(t.w, t.h, 1);
    launch("k_mean", t.w, t.h, 1, t, out, t.w, t.h, t.c);
    return out;
}

D opp(const D& t, bool inverse) {
    D out(t.w, t.h, 3);
    launch("k_opp", t.w, t.h, 1, t, out, t.w, t.h, inverse ? 1 : 0);
    return out;
}

D sub(const D& a, const D& b) {
    D out(a.w, a.h, a.c);
    launch1("k_sub", a.plane() * a.c, a, b, out);
    return out;
}

D sq(const D& a) {
    D out(a.w, a.h, a.c);
    launch1("k_sq", a.plane() * a.c, a, out);
    return out;
}

D filled(int w, int h, int c, float v) {
    D out(w, h, c);
    launch1("k_fill", out.plane() * c, out, v);
    return out;
}

D copy(const D& a) {
    D out(a.w, a.h, a.c);
    launch1("k_copy", a.plane() * a.c, a, out);
    return out;
}

D atrous(const D& t, int level) {
    const int step = 1 << level, pad = 2 * step;
    const int reflect = std::min(t.w, t.h) > pad ? 1 : 0;
    D tmp(t.w, t.h, t.c), out(t.w, t.h, t.c);
    launch("k_atrous_v", t.w, t.h, t.c, t, tmp, t.w, t.h, step, reflect);
    launch("k_atrous_h", t.w, t.h, t.c, tmp, out, t.w, t.h, step, reflect);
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
            launch("k_lk_prod", w, h, 1, i0, i1w, prod, w, h);
            D Sm = sep_blur(prod, kw);
            launch("k_lk_solve", w, h, 1, Sm, flow, weighted, w, h);
            D wb = sep_blur(weighted, ks);
            launch("k_lk_norm", w, h, 1, wb, flow, w, h);
        }
    }
    return flow;
}

D flow_luma(const D& rgb, const FlowLuma& f) {
    D y(rgb.w, rgb.h, 1);
    launch("k_flowluma", rgb.w, rgb.h, 1, rgb, y, rgb.w, rgb.h, f.lo, std::max(f.hi - f.lo, 1e-6f));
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
    const D* obs = nullptr;
    const D* seen = nullptr;
};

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
            fe = box(sq(detail), 1);
            D Jr(w, h, 3);
            launch("k_cohprod", w, h, 1, detail, Jr, w, h);
            const Kern kl = kern(gauss(1.5f * float(1 << level)));
            J = sep_blur(Jr, kl);
            if (obs.b) {
                D osmooth = atrous(obs, level);
                D od = sub(obs, osmooth);
                obs = std::move(osmooth);
                D pr(w, h, 2);
                launch("k_pairs", w, h, 1, od, *look.seen, pr, w, h, od.c);
                P = sep_blur(pr, kl);
            }
        }
        launch("k_keep_look", w, h, 1, detail, energy, luma, left ? Ref{left->b, 0} : Ref{nil, 0}, fe, J, P, result,
               sharpening ? Ref{plain->b, 0} : Ref{nil, 0}, w, h, profs[level], g[0], g[1], g[2], look.detail,
               look.sharpen, sharpen_weight(look.size, level), left ? 1 : 0, P.b ? 1 : 0, sharpening ? 1 : 0);
        cur = std::move(smooth);
    }
    launch1("k_add", result.plane() * 3, result, cur);
    if (sharpening) launch1("k_add", plain->plane(), *plain, cur);
    return result;
}

void limit_halos(D& o, const D& plain, float halo, float size) {
    const int w = o.w, h = o.h, r = halo_radius(size);
    D t(w, h, 1), hi(w, h, 1), lo(w, h, 1);
    launch("k_minmax_h", w, h, 1, plain, t, w, h, r, 1);
    launch("k_minmax_v", w, h, 1, t, hi, w, h, r, 1);
    launch("k_minmax_h", w, h, 1, plain, t, w, h, r, 0);
    launch("k_minmax_v", w, h, 1, t, lo, w, h, r, 0);
    launch("k_halo", w, h, 1, o, hi, lo, w, h, halo);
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
        launch("k_keep", o.w, o.h, 1, detail, energy, luma, left ? Ref{left->b, 0} : Ref{nil, 0}, result, o.w, o.h,
               profs[level], g[0], g[1], g[2], pilot ? 1 : 0, left ? 1 : 0);
        cur = std::move(smooth);
    }
    launch1("k_add", result.plane() * 3, result, cur);
    return result;
}

std::mutex gpu_mutex;  // one denoise at a time on the GPU (instances render in parallel)

}  // namespace

class FrameCache {
public:
    struct Entry {
        uint64_t key;
        RawFrame raw;
        uint64_t used;
    };
    std::vector<Entry> entries;
    uint64_t gen = 0;
    size_t hits = 0, misses = 0;

    ~FrameCache() {
        std::lock_guard<std::mutex> lock(gpu_mutex);
        entries.clear();
    }
    Entry* find(uint64_t key) {
        for (auto& e : entries)
            if (e.key == key) return &e;
        return nullptr;
    }
    void keep_used() {
        entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const Entry& e) { return e.used != gen; }),
                      entries.end());
    }
};

std::shared_ptr<FrameCache> make_frame_cache() { return std::shared_ptr<FrameCache>(new FrameCache); }

bool gpu_available(std::string* err) { return init(err); }

static bool denoise_metal_once(const HostImage& ref_h, const std::vector<Frame>& nb_in, const Params& p,
                               const std::function<bool()>& cancelled, Img& out, std::string* err,
                               FrameCache* cache) {
    try {
        const int w = ref_h.w, h = ref_h.h;
        const int n_side = std::max(0, p.frames);
        tmark("wait");
        auto load = [&](const HostImage& im) -> D {
            if (!cache) return upload_host(im);
            const uint64_t key = content_hash(im);
            timing::mark("hash");
            if (FrameCache::Entry* e = cache->find(key)) {
                e->used = cache->gen;
                ++cache->hits;
                return unpack(e->raw);
            }
            ++cache->misses;
            RawFrame raw = upload_raw(im);
            D d = unpack(raw);
            cache->entries.push_back({key, std::move(raw), cache->gen});
            return d;
        };
        D ref = load(ref_h);
        tmark("upload");
        D luma = mean(ref);
        Img luma_h = download(luma);
        Bands bands = band_edges(luma_h);
        GSamples all;
        GSamples only_valid;
        auto all_samples = [&]() -> const GSamples& {
            if (all.s.index.empty()) all = gsamples(luma_h, bands, nullptr);
            return all;
        };
        tmark("stats");

        std::vector<Frame> nb;
        const int reach = std::max(n_side, 1);
        for (int d = 1; d <= reach; ++d)
            for (int sgn : {-1, 1})
                for (const auto& n : nb_in)
                    if (n.offset == sgn * d && n.img.data && n.img.w == w && n.img.h == h) { nb.push_back(n); break; }

        D fused, neff, sigma, noise, obs, seen;
        std::vector<uint8_t> valid;
        bool has_noise = false;
        if (nb.empty()) {
            fused = copy(ref);
            neff = filled(w, h, 1, 1.f);
        } else {
            FlowLuma fs = flow_setup(luma_h);
            Pyramid pref = pyramid(flow_luma(ref, fs));
            tmark("flow");
            struct Kept { int off; D wj, inside, d2; };
            auto prepare = [&](const Frame& n) {
                Kept k;
                k.off = n.offset;
                tmark("flow");
                D rgb = load(n.img);
                tmark("upload");
                D fl = full_flow(pref, rgb, fs, w, h);
                k.wj = warp_cubic(rgb, fl, &k.inside);
                D d2(w, h, 3);
                launch("k_diff2", w, h, 3, k.wj, ref, d2, w, h);
                k.d2 = box(d2, MATCH_BOX);
                tmark("flow");
                return k;
            };
            std::vector<Kept> nearest;
            for (const auto& n : nb)
                if (std::abs(n.offset) == 1) nearest.push_back(prepare(n));
            std::vector<float> match;
            for (const auto& k : nearest) {
                auto pr = profile(k.d2, all_samples(), MEDIAN);
                if (match.empty()) match = pr;
                else for (size_t i = 0; i < pr.size(); ++i) match[i] = std::min(match[i], pr[i]);
            }
            tmark("stats");
            Kept far_first;
            bool used_far_first = false;
            if (match.empty()) {
                far_first = prepare(nb[0]);
                match = profile(far_first.d2, all_samples(), MEDIAN);
                used_far_first = true;
            }
            D match_px(w, h, 3);
            launch("k_per_pixel", w, h, 1, luma, match_px, w, h, make_prof(match, 3, bands));
            launch("k_clampmin", w, h, 1, match_px, w, h, 1e-12f);
            sigma = D(w, h, 3);
            launch("k_sigma", w, h, 1, match_px, sigma, w, h);

            D acc = copy(ref), wsum = filled(w, h, 1, 1.f), wsq = filled(w, h, 1, 1.f);
            noise = D(w, h, 3);
            D nerr = filled(w, h, 1, INFINITY);
            bool have_noise = false;
            const float tol = std::max(p.motion_tolerance, 1e-3f);
            auto accumulate = [&](const Kept& k) {
                const int average = std::abs(k.off) <= n_side, near = std::abs(k.off) == 1;
                tmark("flow");
                launch("k_temporal", w, h, 1, ref, k.wj, k.inside, k.d2, match_px, acc, wsum, wsq, noise, nerr, w, h,
                       average, near, have_noise ? 0 : 1, tol);
                if (near) have_noise = true;
                // the frame's upload buffers are freed once the GPU is done with them: wait here, so they do
                // not pile up over the neighbours (shared memory is the Mac's RAM)
                sync();
                tmark("temporal");
            };
            size_t ni = 0;
            for (const auto& n : nb) {
                if (cancelled && cancelled()) { abandon(); out = Img(); return true; }
                if (std::abs(n.offset) == 1) {
                    accumulate(nearest[ni++]);
                } else if (used_far_first && n.offset == nb[0].offset) {
                    accumulate(far_first);
                } else {
                    if (std::abs(n.offset) > n_side) continue;
                    Kept k = prepare(n);
                    accumulate(k);
                }
            }
            if (p.detail > 0 && !nearest.empty()) {
                const int K = 1 + int(nearest.size());
                obs = D(w, h, K);
                seen = filled(w, h, K, 1.f);
                launch("k_bright", w, h, 1, ref, obs, w, h);
                for (int k = 1; k < K; ++k) {
                    launch("k_bright", w, h, 1, nearest[k - 1].wj, plane_of(obs, k), w, h);
                    launch1("k_copy", seen.plane(), nearest[k - 1].inside, plane_of(seen, k));
                }
            }
            nearest.clear();
            tmark("temporal");
            fused = D(w, h, 3);
            neff = D(w, h, 1);
            launch("k_finalize", w, h, 1, acc, wsum, wsq, fused, neff, w, h);
            if (have_noise) {
                valid.resize(size_t(w) * h);
                {
                    DB v(valid.size());
                    launch1("k_valid", valid.size(), nerr, v);
                    sync();
                    std::memcpy(valid.data(), v.b.contents, valid.size());
                }
                size_t good = 0;
                for (size_t i = 0; i < valid.size(); ++i) good += valid[i];
                has_noise = double(good) / double(valid.size()) >= 0.05;
            }
            tmark("stats");
        }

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
                launch("k_left", w, h, 1, neff, left, w, h);
            }
            std::vector<Prof> profs;
            if (has_noise) {
                D ncur = opp(noise, false);
                only_valid = gsamples(luma_h, bands, &valid);
                for (int level = 0; level < SCALES; ++level) {
                    D ns = atrous(ncur, level);
                    profs.push_back(make_prof(profile(sub(ncur, ns), only_valid, MAD), 3, bands));
                    ncur = std::move(ns);
                }
            } else {
                D fine = sub(fused_opp, atrous(fused_opp, 0));
                auto low = profile(box(sq(fine), 1), all_samples(), LOW);
                std::vector<float> white(low.size());
                for (size_t i = 0; i < low.size(); ++i) white[i] = std::sqrt(low[i] / QUIET_RATIO) / WHITE_SCALE[0];
                for (int level = 0; level < SCALES; ++level) {
                    std::vector<float> pr(white);
                    for (auto& x : pr) x *= WHITE_SCALE[level];
                    profs.push_back(make_prof(pr, 3, bands));
                }
            }
            tmark("stats");
            D pilot = wavelet_pass(fused_opp, nullptr, luma, profs, g, has_noise ? &left : nullptr);
            if (p.detail <= 0 && p.sharpen <= 0) {
                clean_opp = wavelet_pass(fused_opp, &pilot, luma, profs, g, has_noise ? &left : nullptr);
            } else {
                Look look;
                look.detail = p.detail;
                look.sharpen = p.sharpen;
                look.size = p.sharpen_size;
                if (has_noise && obs.b) {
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
            if (!sigma.b) {
                auto prof = profile(sub(ref, box(ref, 1)), all_samples(), MAD);
                for (auto& x : prof) x *= 1.06f;
                sigma = D(w, h, 3);
                launch("k_per_pixel", w, h, 1, luma, sigma, w, h, make_prof(prof, 3, bands));
            }
            launch("k_unclip", w, h, 1, clean, sigma, w, h, p.shadow_lift);
        }
        tmark("spatial");
        out = download(clean);
        tmark("download");
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        abandon();
        return false;
    }
}

bool denoise_gpu(const HostImage& ref_h, const std::vector<Frame>& nb_in, const Params& p,
                 const std::function<bool()>& cancelled, Img& out, std::string* err, FrameCache* cache) {
    if (!gpu_available(err)) return false;
    std::lock_guard<std::mutex> lock(gpu_mutex);
    @autoreleasepool {
        pooling = true;
        if (cache) {
            ++cache->gen;
            cache->hits = cache->misses = 0;
        }
        bool ok = denoise_metal_once(ref_h, nb_in, p, cancelled, out, err, cache);
        if (!ok && cache && !cache->entries.empty()) {  // short of memory? again, with nothing kept
            cache->entries.clear();
            ++cache->gen;
            timing::note("cache dropped (" + (err ? *err : std::string()) + ")");
            ok = denoise_metal_once(ref_h, nb_in, p, cancelled, out, err, cache);
        }
        if (cache) {
            cache->keep_used();
            if (!ok) cache->entries.clear();
            timing::note("cache " + std::to_string(cache->hits) + " hits " + std::to_string(cache->misses) + " uploads");
        }
        pooling = false;
        pool.clear();  // the planes go back to the system between renders
        return ok;
    }
}

}  // namespace fd
