// Flomfy Denoise: After Effects (and Premiere Pro) wrapper around fd_core, the same denoise as the OpenFX
// plugin (plugin.cpp). SmartFX: the frames around the current one are checked out in PreRender and read in
// place in SmartRender; 8, 16 and 32 bits a channel; multi-frame rendering safe.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "AEConfig.h"
#include "entry.h"
#include "AE_Effect.h"
#include "AE_EffectCB.h"
#include "AE_EffectCBSuites.h"
#include "AE_Macros.h"
#include "AEFX_SuiteHandlerTemplate.h"
#include "Param_Utils.h"

#include "fd_core.h"
#include "fd_timing.h"
#include "ae_version.h"

static_assert(FD_AE_OUTFLAGS == (PF_OutFlag_DEEP_COLOR_AWARE | PF_OutFlag_WIDE_TIME_INPUT), "PiPL out flags");
static_assert(FD_AE_OUTFLAGS2 == (PF_OutFlag2_SUPPORTS_SMART_RENDER | PF_OutFlag2_FLOAT_COLOR_AWARE |
                                 PF_OutFlag2_AUTOMATIC_WIDE_TIME_INPUT | PF_OutFlag2_SUPPORTS_THREADED_RENDERING),
              "PiPL out flags 2");

namespace {

// Parameter order (0 is the layer the effect is on). Never reorder or reuse ids: saved projects keep them.
enum {
    P_INPUT = 0,
    P_OUTPUT,
    P_AMOUNT,
    P_CHROMA,
    P_FRAMES,
    P_KEEP,
    P_TOLERANCE,
    P_SHADOW,
    P_DETAIL,
    P_SHARPEN,
    P_SIZE,
    P_HALO,
    P_MASK,
    P_INVERT,
    P_MIX,
    P_COUNT
};
// disk ids (stable, 1-based)
enum {
    ID_OUTPUT = 1, ID_AMOUNT, ID_CHROMA, ID_FRAMES, ID_KEEP, ID_TOLERANCE, ID_SHADOW, ID_DETAIL, ID_SHARPEN,
    ID_SIZE, ID_HALO, ID_MASK, ID_INVERT, ID_MIX
};

constexpr int MAX_REACH = 15;
// checkout ids, unique within one PreRender as After Effects requires: the input at offset d is IN_ID + d,
// the mask MASK_ID, and PROBE_ID the first look at the input that finds its full extent
constexpr int PROBE_ID = 10;
constexpr int IN_ID = 100;
constexpr int MASK_ID = 1000;

// Frames kept on the GPU (the "keep frames on GPU" option): one cache for the plugin, shared by every
// instance and render thread (frames are matched by a hash of their pixels, so sharing is safe; the GPU
// path takes one render at a time).
std::mutex cache_mutex;
std::shared_ptr<fd::FrameCache> shared_cache;

std::shared_ptr<fd::FrameCache> frame_cache(bool keep) {
    std::lock_guard<std::mutex> lk(cache_mutex);
    if (!keep) {
        shared_cache.reset();  // the GPU memory goes back once no render holds it
        return nullptr;
    }
    if (!shared_cache) shared_cache = fd::make_frame_cache();
    return shared_cache;
}

// ---- parameters

PF_Err About(PF_InData* in_data, PF_OutData* out_data) {
    PF_SPRINTF(out_data->return_msg, "Flomfy Denoise %d.%d\rTemporal (optical flow) and wavelet denoise.\r"
               "https://github.com/lukaszomasta/Flomfy_Denoise_OFX", FD_AE_MAJOR, FD_AE_MINOR);
    return PF_Err_NONE;
}

PF_Err GlobalSetup(PF_InData* in_data, PF_OutData* out_data) {
    out_data->my_version = PF_VERSION(FD_AE_MAJOR, FD_AE_MINOR, FD_AE_BUG, PF_Stage_RELEASE, FD_AE_BUILD);
    static_assert(PF_VERSION(FD_AE_MAJOR, FD_AE_MINOR, FD_AE_BUG, PF_Stage_RELEASE, FD_AE_BUILD) == FD_AE_VERSION,
                  "PiPL version");
    out_data->out_flags = FD_AE_OUTFLAGS;
    out_data->out_flags2 = FD_AE_OUTFLAGS2;
    return PF_Err_NONE;
}

PF_Err ParamsSetup(PF_InData* in_data, PF_OutData* out_data) {
    PF_Err err = PF_Err_NONE;
    PF_ParamDef def;

    AEFX_CLR_STRUCT(def);
    PF_ADD_POPUP("Output", 2, 1, "Result|Noise", ID_OUTPUT);

    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Amount", 0, 10, 0, 4, 1, PF_Precision_HUNDREDTHS, 0, 0, ID_AMOUNT);

    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Chroma", 0, 10, 0, 10, 1.5, PF_Precision_HUNDREDTHS, 0, 0, ID_CHROMA);

    AEFX_CLR_STRUCT(def);
    PF_ADD_SLIDER("Frames", 0, MAX_REACH, 0, MAX_REACH, 7, ID_FRAMES);

    AEFX_CLR_STRUCT(def);
    PF_ADD_CHECKBOXX("Keep frames on GPU", FALSE, 0, ID_KEEP);

    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Motion tolerance", 0.05, 5, 0.05, 5, 1, PF_Precision_HUNDREDTHS, 0, 0, ID_TOLERANCE);

    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Shadow lift", 0, 1, 0, 1, 0, PF_Precision_HUNDREDTHS, 0, 0, ID_SHADOW);

    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Detail", 0, 1, 0, 1, 0, PF_Precision_HUNDREDTHS, 0, 0, ID_DETAIL);

    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Sharpen", 0, 2, 0, 2, 0, PF_Precision_HUNDREDTHS, 0, 0, ID_SHARPEN);

    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Sharpen size", 0.5, 8, 0.5, 8, 1, PF_Precision_HUNDREDTHS, 0, 0, ID_SIZE);

    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Halo", 0, 1, 0, 1, 0.1, PF_Precision_HUNDREDTHS, 0, 0, ID_HALO);

    AEFX_CLR_STRUCT(def);
    PF_ADD_LAYER("Mask layer", PF_LayerDefault_NONE, ID_MASK);

    AEFX_CLR_STRUCT(def);
    PF_ADD_CHECKBOXX("Invert mask", FALSE, 0, ID_INVERT);

    AEFX_CLR_STRUCT(def);
    PF_ADD_FLOAT_SLIDERX("Mix", 0, 1, 0, 1, 1, PF_Precision_HUNDREDTHS, 0, 0, ID_MIX);

    out_data->num_params = P_COUNT;
    return err;
}

// A parameter's value at the current time (SmartFX hands no params to the render calls).
struct Values {
    fd::Params p;
    int output = 1;  // 1 result, 2 noise
    bool keep = false, invert = false;
    float mix = 1.f;
};

PF_Err read_values(PF_InData* in_data, Values& v) {
    PF_Err err = PF_Err_NONE;
    auto get = [&](int index, PF_ParamDef& def) -> PF_Err {
        AEFX_CLR_STRUCT(def);
        return PF_CHECKOUT_PARAM(in_data, index, in_data->current_time, in_data->time_step, in_data->time_scale,
                                 &def);
    };
    auto put = [&](PF_ParamDef& def) { PF_CHECKIN_PARAM(in_data, &def); };
    PF_ParamDef d;
    auto fs = [&](int index, float& out) {
        if (!err && !(err = get(index, d))) { out = float(d.u.fs_d.value); put(d); }
    };
    fs(P_AMOUNT, v.p.amount);
    fs(P_CHROMA, v.p.chroma);
    fs(P_TOLERANCE, v.p.motion_tolerance);
    fs(P_SHADOW, v.p.shadow_lift);
    fs(P_DETAIL, v.p.detail);
    fs(P_SHARPEN, v.p.sharpen);
    fs(P_SIZE, v.p.sharpen_size);
    fs(P_HALO, v.p.halo);
    fs(P_MIX, v.mix);
    if (!err && !(err = get(P_FRAMES, d))) { v.p.frames = d.u.sd.value; put(d); }
    if (!err && !(err = get(P_OUTPUT, d))) { v.output = d.u.pd.value; put(d); }
    if (!err && !(err = get(P_KEEP, d))) { v.keep = d.u.bd.value != 0; put(d); }
    if (!err && !(err = get(P_INVERT, d))) { v.invert = d.u.bd.value != 0; put(d); }
    return err;
}

bool nothing_to_do(const Values& v) {
    const bool none = v.p.amount <= 0 && v.p.frames <= 0 && v.p.shadow_lift <= 0 && v.p.sharpen <= 0;
    return v.output == 1 && (v.mix <= 0 || none);
}

// ---- SmartFX

// The data PreRender hands to SmartRender.
struct RenderInfo {
    Values v;
    int lo = 0, hi = 0;          // neighbour offsets checked out
    bool pass = false;           // nothing to do: copy the input
    bool mask = false;
};

void delete_info(void* p) { delete static_cast<RenderInfo*>(p); }

bool empty(const PF_LRect& r) { return r.right <= r.left || r.bottom <= r.top; }

PF_Err PreRender(PF_InData* in_data, PF_OutData* out_data, PF_PreRenderExtra* extra) {
    PF_Err err = PF_Err_NONE;
    std::unique_ptr<RenderInfo> info(new RenderInfo);
    if ((err = read_values(in_data, info->v))) return err;
    info->pass = nothing_to_do(info->v);

    // the whole frame: the flow and the noise measurement look at all of it
    PF_RenderRequest req = extra->input->output_request;
    req.preserve_rgb_of_zero_alpha = TRUE;
    req.channel_mask = PF_ChannelMask_ARGB;
    PF_CheckoutResult cur;
    // passing through needs only the requested area; denoising first probes for the layer's full extent
    if ((err = extra->cb->checkout_layer(in_data->effect_ref, P_INPUT, info->pass ? IN_ID : PROBE_ID, &req,
                                         in_data->current_time, in_data->time_step, in_data->time_scale, &cur)))
        return err;
    if (!info->pass) {
        req.rect = cur.max_result_rect;
        if ((err = extra->cb->checkout_layer(in_data->effect_ref, P_INPUT, IN_ID, &req, in_data->current_time,
                                             in_data->time_step, in_data->time_scale, &cur)))
            return err;
        // neighbours: +-max(frames, 1) (the nearest frames measure the noise even at frames 0). Frames the
        // layer does not have (before its first frame, after its last) come back empty and are left out.
        const int reach = std::max(1, std::min(MAX_REACH, info->v.p.frames));
        info->lo = -reach;
        info->hi = reach;
        for (int d = -reach; d <= reach; ++d) {
            if (d == 0) continue;
            PF_CheckoutResult r;
            if ((err = extra->cb->checkout_layer(in_data->effect_ref, P_INPUT, IN_ID + d, &req,
                                                 in_data->current_time + d * in_data->time_step,
                                                 in_data->time_step, in_data->time_scale, &r)))
                return err;
        }
        // the mask layer, when one is set (an unset layer parameter checks out empty)
        PF_RenderRequest mreq = req;
        PF_CheckoutResult m;
        if (!extra->cb->checkout_layer(in_data->effect_ref, P_MASK, MASK_ID, &mreq, in_data->current_time,
                                       in_data->time_step, in_data->time_scale, &m))
            info->mask = !empty(m.max_result_rect);
    }
    extra->output->result_rect = cur.result_rect;
    extra->output->max_result_rect = cur.max_result_rect;
    extra->output->solid = FALSE;
    extra->output->pre_render_data = info.release();
    extra->output->delete_pre_render_data_func = delete_info;
    return err;
}

// the image a checked out world holds, as fd_core reads it (no copy): After Effects' ARGB, top row first
bool host_image(PF_InData* in_data, PF_EffectWorld* w, fd::HostImage& h) {
    if (!w || !w->data) return false;
    AEFX_SuiteScoper<PF_WorldSuite2> ws(in_data, kPFWorldSuite, kPFWorldSuiteVersion2);
    PF_PixelFormat fmt = PF_PixelFormat_INVALID;
    if (ws->PF_GetPixelFormat(w, &fmt)) return false;
    switch (fmt) {
        case PF_PixelFormat_ARGB32: h.depth = fd::Depth::U8; break;
        case PF_PixelFormat_ARGB64: h.depth = fd::Depth::U15; break;
        case PF_PixelFormat_ARGB128: h.depth = fd::Depth::Float; break;
        default: return false;
    }
    h.data = w->data;
    h.row_bytes = std::ptrdiff_t(w->rowbytes);
    h.w = w->width;
    h.h = w->height;
    h.nc = 4;
    h.red = 1;
    h.bottom_up = false;
    return true;
}

template <class Px>
struct Range;
template <> struct Range<PF_Pixel8> {
    static float in(A_u_char v) { return v / 255.f; }
    static A_u_char out(float v) { return A_u_char(std::lround(std::fmin(std::fmax(v, 0.f), 1.f) * 255.f)); }
};
template <> struct Range<PF_Pixel16> {
    static float in(A_u_short v) { return v / 32768.f; }
    static A_u_short out(float v) { return A_u_short(std::lround(std::fmin(std::fmax(v, 0.f), 1.f) * 32768.f)); }
};
template <> struct Range<PF_PixelFloat> {
    static float in(PF_FpShort v) { return v; }
    static PF_FpShort out(float v) { return v; }
};

// out = in + (clean - in) * mix * mask (or the noise: in - that); alpha as it came. Pixel (x, y) of the
// output is pixel (x + ox, y + oy) of the input (the clean planes have the input's size).
template <class Px>
void write(const PF_EffectWorld* in, PF_EffectWorld* out, const fd::Img& clean, const Values& v,
           const fd::HostImage* mask, int ox, int oy) {
    using R = Range<Px>;
    const int w = std::min(out->width, in->width - ox), h = std::min(out->height, in->height - oy);
    fd::parallel_rows(std::max(0, h), [&](int b, int e) {
        for (int y = b; y < e; ++y) {
            const Px* s = reinterpret_cast<const Px*>(static_cast<const char*>(static_cast<const void*>(in->data)) +
                                                      std::ptrdiff_t(y + oy) * in->rowbytes) + ox;
            Px* d = reinterpret_cast<Px*>(static_cast<char*>(static_cast<void*>(out->data)) +
                                          std::ptrdiff_t(y) * out->rowbytes);
            const size_t row = size_t(y + oy) * clean.w + ox;
            for (int x = 0; x < w; ++x) {
                float m = v.mix;
                if (mask) {
                    float mv = 0.f;  // the mask layer's luminance (premultiplied: transparent is 0)
                    if (x + ox < mask->w && y + oy < mask->h) {
                        const Px* mp = reinterpret_cast<const Px*>(mask->row(y + oy)) + x + ox;
                        mv = 0.2126f * R::in(mp->red) + 0.7152f * R::in(mp->green) + 0.0722f * R::in(mp->blue);
                        mv = std::fmin(std::fmax(mv, 0.f), 1.f);
                    }
                    m *= v.invert ? 1.f - mv : mv;
                }
                const float src[3] = {R::in(s[x].red), R::in(s[x].green), R::in(s[x].blue)};
                float res[3];
                for (int k = 0; k < 3; ++k) {
                    const float r = src[k] + (clean.ch(k)[row + x] - src[k]) * m;
                    res[k] = v.output == 2 ? src[k] - r : r;
                }
                d[x].alpha = s[x].alpha;
                d[x].red = R::out(res[0]);
                d[x].green = R::out(res[1]);
                d[x].blue = R::out(res[2]);
            }
        }
    });
}

PF_Err copy_world(PF_InData* in_data, PF_EffectWorld* in, PF_EffectWorld* out) {
    AEFX_SuiteScoper<PF_WorldTransformSuite1> ts(in_data, kPFWorldTransformSuite, kPFWorldTransformSuiteVersion1);
    return ts->copy(in_data->effect_ref, in, out, nullptr, nullptr);
}

PF_Err SmartRender(PF_InData* in_data, PF_OutData* out_data, PF_SmartRenderExtra* extra) {
    PF_Err err = PF_Err_NONE;
    const RenderInfo* info = static_cast<const RenderInfo*>(extra->input->pre_render_data);
    if (!info) return PF_Err_BAD_CALLBACK_PARAM;
    const double t = double(in_data->current_time) / in_data->time_step;
    std::unique_ptr<fd::timing::Timing> timing;
    if (fd::timing::target()) timing.reset(new fd::timing::Timing("frame " + std::to_string(std::lround(t))));

    PF_EffectWorld *in = nullptr, *out = nullptr;
    if ((err = extra->cb->checkout_layer_pixels(in_data->effect_ref, IN_ID, &in))) return err;
    if ((err = extra->cb->checkout_output(in_data->effect_ref, &out))) return err;
    if (!in || !out) return err;
    fd::HostImage ref;
    if (info->pass || !host_image(in_data, in, ref)) {
        if (timing) timing->cancel();
        return copy_world(in_data, in, out);
    }
    fd::timing::mark("fetch");

    std::vector<fd::Frame> nb;
    for (int d = info->lo; d <= info->hi; ++d) {
        if (d == 0) continue;
        PF_EffectWorld* w = nullptr;
        if (extra->cb->checkout_layer_pixels(in_data->effect_ref, IN_ID + d, &w) || !w) continue;
        fd::HostImage h;
        if (!host_image(in_data, w, h) || h.w != ref.w || h.h != ref.h || h.depth != ref.depth) continue;
        nb.push_back({d, h});
    }
    fd::timing::mark("fetch");
    std::shared_ptr<fd::FrameCache> cache = frame_cache(info->v.keep);
    fd::Img clean = fd::denoise(ref, nb, info->v.p, [in_data] { return PF_ABORT(in_data) != PF_Err_NONE; },
                                cache.get());
    if ((err = PF_ABORT(in_data)) || clean.v.empty()) {
        if (timing) timing->cancel();
        return err;
    }
    if (timing) {
        timing->note(std::to_string(ref.w) + "x" + std::to_string(ref.h) + " frames " +
                     std::to_string(info->v.p.frames) + " got " + std::to_string(nb.size()) + " neighbours");
        timing->mark("free");
    }

    fd::HostImage mask;
    PF_EffectWorld* mw = nullptr;
    const bool has_mask = info->mask && !extra->cb->checkout_layer_pixels(in_data->effect_ref, MASK_ID, &mw) &&
                          host_image(in_data, mw, mask) && mask.depth == ref.depth;

    // the output's place in the input: its rectangle's corner in the layer, less the input's
    const int ox = std::max(0, int(extra->input->output_request.rect.left) - int(in->origin_x));
    const int oy = std::max(0, int(extra->input->output_request.rect.top) - int(in->origin_y));
    const int ox2 = out->width == in->width ? 0 : ox, oy2 = out->height == in->height ? 0 : oy;
    switch (ref.depth) {
        case fd::Depth::U8: write<PF_Pixel8>(in, out, clean, info->v, has_mask ? &mask : nullptr, ox2, oy2); break;
        case fd::Depth::U15: write<PF_Pixel16>(in, out, clean, info->v, has_mask ? &mask : nullptr, ox2, oy2); break;
        default: write<PF_PixelFloat>(in, out, clean, info->v, has_mask ? &mask : nullptr, ox2, oy2);
    }
    fd::timing::mark("write");
    return err;
}

}  // namespace

extern "C" DllExport PF_Err PluginDataEntryFunction2(PF_PluginDataPtr inPtr, PF_PluginDataCB2 inPluginDataCallBackPtr,
                                                     SPBasicSuite* inSPBasicSuitePtr, const char* inHostName,
                                                     const char* inHostVersion) {
    PF_Err result = PF_Err_INVALID_CALLBACK;
    PF_REGISTER_EFFECT_EXT2(inPtr, inPluginDataCallBackPtr, FD_AE_NAME, FD_AE_MATCH_NAME, FD_AE_CATEGORY,
                            AE_RESERVED_INFO, "EffectMain", FD_AE_URL);  // sets result
    return result;
}

extern "C" DllExport PF_Err EffectMain(PF_Cmd cmd, PF_InData* in_data, PF_OutData* out_data, PF_ParamDef* params[],
                                       PF_LayerDef* output, void* extra) {
    PF_Err err = PF_Err_NONE;
    try {
        switch (cmd) {
            case PF_Cmd_ABOUT: err = About(in_data, out_data); break;
            case PF_Cmd_GLOBAL_SETUP: err = GlobalSetup(in_data, out_data); break;
            case PF_Cmd_PARAMS_SETUP: err = ParamsSetup(in_data, out_data); break;
            case PF_Cmd_SMART_PRE_RENDER:
                err = PreRender(in_data, out_data, static_cast<PF_PreRenderExtra*>(extra));
                break;
            case PF_Cmd_SMART_RENDER:
                err = SmartRender(in_data, out_data, static_cast<PF_SmartRenderExtra*>(extra));
                break;
            default: break;
        }
    } catch (const std::bad_alloc&) {
        err = PF_Err_OUT_OF_MEMORY;
    } catch (...) {
        err = PF_Err_INTERNAL_STRUCT_DAMAGED;
    }
    return err;
}
