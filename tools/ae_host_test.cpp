// A stand-in for After Effects: loads the After Effects plugin, runs it the way After Effects does (global
// setup, parameter setup, SmartFX pre-render and render, frames checked out around the current one) on a clip
// from tests/data, and writes the result as fd_cli does (float RGB, top row first), so tools/check_ref.py can
// compare it.
//   ae_host_test <plugin> <clip.raw> <out.raw> <ref frame> <bpc 8|16|32> frames amount chroma tol shadow detail
//                sharpen size halo [noise]
// Windows: the .aex; macOS: the .plugin bundle's executable.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "AEConfig.h"
#include "AE_Effect.h"
#include "AE_EffectCB.h"
#include "AE_EffectCBSuites.h"
#include "AE_EffectVers.h"
#include "SPBasic.h"

#ifdef AE_OS_WIN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

typedef PF_Err (*EffectMainFn)(PF_Cmd, PF_InData*, PF_OutData*, PF_ParamDef*[], PF_LayerDef*, void*);

namespace {

struct Host {
    int n = 0, w = 0, h = 0, bpc = 32;
    std::vector<std::vector<unsigned char>> frames;  // ARGB worlds' pixels
    std::vector<PF_EffectWorld> worlds;
    std::vector<unsigned char> out_px;
    PF_EffectWorld out{};
    std::vector<PF_ParamDef> params;      // as the plugin added them; index 0: the layer
    std::map<A_long, A_long> checkouts;   // checkout id -> frame (-1: nothing there)
    std::map<const PF_EffectWorld*, PF_PixelFormat> formats;
};
Host H;

PF_PixelFormat format() {
    return H.bpc == 8 ? PF_PixelFormat_ARGB32 : H.bpc == 16 ? PF_PixelFormat_ARGB64 : PF_PixelFormat_ARGB128;
}
int pixel_bytes() { return H.bpc == 8 ? 4 : H.bpc == 16 ? 8 : 16; }

void make_world(PF_EffectWorld& wd, std::vector<unsigned char>& px) {
    std::memset(&wd, 0, sizeof wd);
    wd.width = H.w;
    wd.height = H.h;
    wd.rowbytes = H.w * pixel_bytes() + 32;  // padded rows, as hosts do
    px.assign(size_t(wd.rowbytes) * H.h, 0);
    wd.data = reinterpret_cast<PF_PixelPtr>(px.data());
    if (H.bpc == 16) wd.world_flags = PF_WorldFlag_DEEP;
    H.formats[&wd] = format();
}

// ---- the host's callbacks

SPErr acquire(const char* name, int32 version, const void** suite);
SPErr release(const char*, int32) { return kSPNoError; }
SPBasicSuite basic = [] {
    SPBasicSuite b;
    std::memset(&b, 0, sizeof b);
    b.AcquireSuite = acquire;
    b.ReleaseSuite = release;
    return b;
}();

PF_Err get_format(const PF_EffectWorld* w, PF_PixelFormat* f) {
    auto it = H.formats.find(w);
    if (it == H.formats.end()) return PF_Err_BAD_CALLBACK_PARAM;
    *f = it->second;
    return PF_Err_NONE;
}
PF_WorldSuite2 world_suite = [] {
    PF_WorldSuite2 s;
    std::memset(&s, 0, sizeof s);
    s.PF_GetPixelFormat = get_format;
    return s;
}();
PF_Err copy(PF_ProgPtr, PF_EffectWorld* src, PF_EffectWorld* dst, PF_Rect*, PF_Rect*) {
    for (int y = 0; y < src->height; ++y)
        std::memcpy(reinterpret_cast<char*>(dst->data) + size_t(y) * dst->rowbytes,
                    reinterpret_cast<const char*>(src->data) + size_t(y) * src->rowbytes, size_t(H.w) * pixel_bytes());
    return PF_Err_NONE;
}
PF_WorldTransformSuite1 transform_suite = [] {
    PF_WorldTransformSuite1 s;
    std::memset(&s, 0, sizeof s);
    s.copy = copy;
    return s;
}();

SPErr acquire(const char* name, int32 version, const void** suite) {
    if (!std::strcmp(name, kPFWorldSuite) && version == kPFWorldSuiteVersion2) { *suite = &world_suite; return kSPNoError; }
    if (!std::strcmp(name, kPFWorldTransformSuite) && version == kPFWorldTransformSuiteVersion1) {
        *suite = &transform_suite;
        return kSPNoError;
    }
    std::fprintf(stderr, "suite not provided: %s %d\n", name, int(version));
    *suite = nullptr;
    return kSPSuiteNotFoundError;
}

PF_Err add_param(PF_ProgPtr, PF_ParamIndex, PF_ParamDefPtr def) {
    H.params.push_back(*def);
    return PF_Err_NONE;
}
PF_Err checkout_param(PF_ProgPtr, PF_ParamIndex i, A_long, A_long, A_u_long, PF_ParamDef* p) {
    if (i < 0 || i >= PF_ParamIndex(H.params.size())) return PF_Err_BAD_CALLBACK_PARAM;
    *p = H.params[i];
    return PF_Err_NONE;
}
PF_Err checkin_param(PF_ProgPtr, PF_ParamDef*) { return PF_Err_NONE; }
PF_Err no_abort(PF_ProgPtr) { return PF_Err_NONE; }

PF_Err checkout_layer(PF_ProgPtr, PF_ParamIndex index, A_long id, const PF_RenderRequest*, A_long time,
                      A_long step, A_u_long, PF_CheckoutResult* r) {
    std::memset(r, 0, sizeof *r);
    if (H.checkouts.count(id)) {  // After Effects: "checkout id is not unique"
        std::fprintf(stderr, "checkout id %d is not unique\n", int(id));
        return PF_Err_BAD_CALLBACK_PARAM;
    }
    const A_long f = time / step;
    const bool there = index == 0 && f >= 0 && f < H.n;  // the mask layer: <none>
    H.checkouts[id] = there ? f : -1;
    if (there) {
        r->result_rect = {0, 0, H.w, H.h};
        r->max_result_rect = {0, 0, H.w, H.h};
        r->ref_width = H.w;
        r->ref_height = H.h;
    }
    return PF_Err_NONE;
}
PF_Err checkout_layer_pixels(PF_ProgPtr, A_long id, PF_EffectWorld** px) {
    auto it = H.checkouts.find(id);
    if (it == H.checkouts.end()) return PF_Err_BAD_CALLBACK_PARAM;
    *px = it->second < 0 ? nullptr : &H.worlds[it->second];
    return PF_Err_NONE;
}
PF_Err checkin_layer_pixels(PF_ProgPtr, A_long) { return PF_Err_NONE; }
PF_Err checkout_output(PF_ProgPtr, PF_EffectWorld** o) {
    *o = &H.out;
    return PF_Err_NONE;
}

float get(const unsigned char* px, int k) {  // k: 0 A, 1 R, 2 G, 3 B
    if (H.bpc == 8) return px[k] / 255.f;
    if (H.bpc == 16) return reinterpret_cast<const uint16_t*>(px)[k] / 32768.f;
    return reinterpret_cast<const float*>(px)[k];
}
void put(unsigned char* px, int k, float v) {
    if (H.bpc == 8) px[k] = (unsigned char)std::lround(std::fmin(std::fmax(v, 0.f), 1.f) * 255.f);
    else if (H.bpc == 16) reinterpret_cast<uint16_t*>(px)[k] = (uint16_t)std::lround(std::fmin(std::fmax(v, 0.f), 1.f) * 32768.f);
    else reinterpret_cast<float*>(px)[k] = v;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 15) {
        std::fprintf(stderr, "usage: ae_host_test plugin clip.raw out.raw ref bpc frames amount chroma tol shadow "
                             "detail sharpen size halo [noise]\n");
        return 2;
    }
    const int ref = std::atoi(argv[4]);
    H.bpc = std::atoi(argv[5]);
    std::ifstream f(argv[2], std::ios::binary);
    int32_t hdr[3];
    f.read(reinterpret_cast<char*>(hdr), 12);
    H.n = hdr[0];
    H.h = hdr[1];
    H.w = hdr[2];
    H.frames.resize(H.n);
    H.worlds.resize(H.n);
    std::vector<float> rgb(size_t(H.w) * H.h * 3);
    for (int i = 0; i < H.n; ++i) {
        f.read(reinterpret_cast<char*>(rgb.data()), rgb.size() * 4);
        make_world(H.worlds[i], H.frames[i]);
        for (int y = 0; y < H.h; ++y)
            for (int x = 0; x < H.w; ++x) {
                unsigned char* px = H.frames[i].data() + size_t(y) * H.worlds[i].rowbytes + size_t(x) * pixel_bytes();
                put(px, 0, 1.f);
                for (int k = 0; k < 3; ++k) put(px, k + 1, rgb[(size_t(y) * H.w + x) * 3 + k]);
            }
    }
    make_world(H.out, H.out_px);

#ifdef AE_OS_WIN
    HMODULE lib = LoadLibraryA(argv[1]);
    EffectMainFn effect = lib ? reinterpret_cast<EffectMainFn>(GetProcAddress(lib, "EffectMain")) : nullptr;
#else
    void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    EffectMainFn effect = lib ? reinterpret_cast<EffectMainFn>(dlsym(lib, "EffectMain")) : nullptr;
#endif
    if (!effect) {
        std::fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }

    PF_InData in;
    std::memset(&in, 0, sizeof in);
    PF_OutData out;
    std::memset(&out, 0, sizeof out);
    in.effect_ref = reinterpret_cast<PF_ProgPtr>(&H);
    in.pica_basicP = &basic;
    in.inter.checkout_param = checkout_param;
    in.inter.checkin_param = checkin_param;
    in.inter.add_param = add_param;
    in.inter.abort = no_abort;
    in.time_scale = 24;
    in.time_step = 1;
    in.current_time = ref;
    in.width = H.w;
    in.height = H.h;
    in.downsample_x = in.downsample_y = {1, 1};
    in.version.major = PF_PLUG_IN_VERSION;
    in.version.minor = PF_PLUG_IN_SUBVERS;

    PF_Err err = effect(PF_Cmd_GLOBAL_SETUP, &in, &out, nullptr, nullptr, nullptr);
    std::printf("global setup %d: flags %#x %#x version %u\n", int(err), unsigned(out.out_flags),
                unsigned(out.out_flags2), unsigned(out.my_version));
    PF_ParamDef layer;
    std::memset(&layer, 0, sizeof layer);
    layer.param_type = PF_Param_LAYER;
    H.params.push_back(layer);
    err = err ? err : effect(PF_Cmd_PARAMS_SETUP, &in, &out, nullptr, nullptr, nullptr);
    std::printf("params setup %d: %d params (num_params %d)\n", int(err), int(H.params.size()), int(out.num_params));
    if (err || int(H.params.size()) != out.num_params) return 1;

    // settings: order of ae_plugin.cpp's parameters
    auto fs = [&](int i, const char* v) { H.params[i].u.fs_d.value = std::atof(v); };
    H.params[4].u.sd.value = std::atoi(argv[6]);  // frames
    fs(2, argv[7]);                               // amount
    fs(3, argv[8]);                               // chroma
    fs(6, argv[9]);                               // motion tolerance
    fs(7, argv[10]);                              // shadow lift
    fs(8, argv[11]);                              // detail
    fs(9, argv[12]);                              // sharpen
    fs(10, argv[13]);                             // sharpen size
    fs(11, argv[14]);                             // halo
    if (argc > 15) H.params[1].u.pd.value = 2;    // output: noise

    PF_PreRenderInput pin;
    std::memset(&pin, 0, sizeof pin);
    pin.output_request.rect = {0, 0, H.w, H.h};
    pin.output_request.field = PF_Field_FRAME;
    pin.output_request.channel_mask = PF_ChannelMask_ARGB;
    pin.bitdepth = short(H.bpc);
    PF_PreRenderOutput pout;
    std::memset(&pout, 0, sizeof pout);
    PF_PreRenderCallbacks pcb;
    std::memset(&pcb, 0, sizeof pcb);
    pcb.checkout_layer = checkout_layer;
    PF_PreRenderExtra pre{&pin, &pout, &pcb};
    err = effect(PF_Cmd_SMART_PRE_RENDER, &in, &out, nullptr, nullptr, &pre);
    std::printf("pre-render %d: %d checkouts, result %dx%d\n", int(err), int(H.checkouts.size()),
                int(pout.result_rect.right - pout.result_rect.left), int(pout.result_rect.bottom - pout.result_rect.top));
    if (err) return 1;

    PF_SmartRenderInput sin;
    std::memset(&sin, 0, sizeof sin);
    sin.output_request = pin.output_request;
    sin.bitdepth = short(H.bpc);
    sin.pre_render_data = pout.pre_render_data;
    PF_SmartRenderCallbacks scb;
    std::memset(&scb, 0, sizeof scb);
    scb.checkout_layer_pixels = checkout_layer_pixels;
    scb.checkin_layer_pixels = checkin_layer_pixels;
    scb.checkout_output = checkout_output;
    PF_SmartRenderExtra sr{&sin, &scb};
    err = effect(PF_Cmd_SMART_RENDER, &in, &out, nullptr, nullptr, &sr);
    if (pout.delete_pre_render_data_func) pout.delete_pre_render_data_func(pout.pre_render_data);
    std::printf("render %d\n", int(err));
    if (err) return 1;

    // the output as fd_cli writes it; alpha must have come through
    std::vector<float> res(size_t(H.w) * H.h * 3);
    int bad_alpha = 0;
    for (int y = 0; y < H.h; ++y)
        for (int x = 0; x < H.w; ++x) {
            const unsigned char* px = H.out_px.data() + size_t(y) * H.out.rowbytes + size_t(x) * pixel_bytes();
            bad_alpha += get(px, 0) != 1.f;
            for (int k = 0; k < 3; ++k) res[(size_t(y) * H.w + x) * 3 + k] = get(px, k + 1);
        }
    std::ofstream(argv[3], std::ios::binary).write(reinterpret_cast<const char*>(res.data()), res.size() * 4);
    std::printf("alpha changed at %d pixels\n", bad_alpha);
    return bad_alpha ? 1 : 0;
}
