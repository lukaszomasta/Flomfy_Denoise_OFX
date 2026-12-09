// Flomfy Denoise: OpenFX wrapper around fd_core (temporal + wavelet denoise).
// Hosts: anything with OpenFX temporal clip access (Nuke, Flame, Resolve / Fusion, Natron, JOS ...).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>

#include "fd_core.h"
#include "fd_timing.h"
#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"

#define PLUGIN_ID "com.flomfy.FlomfyDenoise"
#define PLUGIN_VERSION_MAJOR 1
#define PLUGIN_VERSION_MINOR 0

namespace {

const char* kOutput = "output";
const char* kAmount = "amount";
const char* kChroma = "chroma";
const char* kFrames = "frames";
const char* kTolerance = "motionTolerance";
const char* kShadowLift = "shadowLift";
const char* kDetail = "detail";
const char* kSharpen = "sharpen";
const char* kSharpenSize = "sharpenSize";
const char* kHalo = "halo";
const char* kInvertMask = "invertMask";
const char* kMix = "mix";
const char* kKeepFrames = "keepFrames";
const char* kMaskClip = "Mask";

// ---- pixels in and out (float, half, 16-bit and 8-bit; RGB or RGBA)

float half_to_float(uint16_t h) {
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

uint16_t float_to_half(float f) {  // round to nearest even
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = uint16_t((x >> 16) & 0x8000);
    const uint32_t ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return sign | 0x7c00 | (ax > 0x7f800000u ? 0x200 : 0);  // inf / nan
    if (ax >= 0x477ff000u) return sign | 0x7c00;                                     // overflow
    if (ax < 0x38800000u) {                                                         // subnormal or 0
        if (ax < 0x33000000u) return sign;
        const uint32_t e = ax >> 23, m = (ax & 0x7fffff) | 0x800000;
        const int shift = 126 - int(e);
        uint32_t r = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1))) ++r;
        return sign | uint16_t(r);
    }
    uint32_t r = ((ax - 0x38000000u) >> 13);
    const uint32_t rem = ax & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) ++r;
    return sign | uint16_t(r);
}

int components(OFX::PixelComponentEnum c) {
    switch (c) {
        case OFX::ePixelComponentRGBA: return 4;
        case OFX::ePixelComponentRGB: return 3;
        case OFX::ePixelComponentAlpha: return 1;
        default: return 0;
    }
}

float read_px(const void* row, int i, OFX::BitDepthEnum d) {
    switch (d) {
        case OFX::eBitDepthUByte: return static_cast<const unsigned char*>(row)[i] / 255.f;
        case OFX::eBitDepthUShort: return static_cast<const unsigned short*>(row)[i] / 65535.f;
        case OFX::eBitDepthHalf: return half_to_float(static_cast<const uint16_t*>(row)[i]);
        default: return static_cast<const float*>(row)[i];
    }
}

void write_px(void* row, int i, OFX::BitDepthEnum d, float v) {
    switch (d) {
        case OFX::eBitDepthUByte:
            static_cast<unsigned char*>(row)[i] = (unsigned char)std::lround(std::fmin(std::fmax(v, 0.f), 1.f) * 255.f);
            break;
        case OFX::eBitDepthUShort:
            static_cast<unsigned short*>(row)[i] = (unsigned short)std::lround(std::fmin(std::fmax(v, 0.f), 1.f) * 65535.f);
            break;
        case OFX::eBitDepthHalf: static_cast<uint16_t*>(row)[i] = float_to_half(v); break;
        default: static_cast<float*>(row)[i] = v;
    }
}

// The host's image as the core reads it (no copy): OpenFX rows go up the picture, from the bottom row.
fd::HostImage host_image(const OFX::Image& img) {
    fd::HostImage h;
    const OfxRectI b = img.getBounds();
    h.data = img.getPixelData();
    h.row_bytes = std::ptrdiff_t(img.getRowBytes());
    h.w = b.x2 - b.x1;
    h.h = b.y2 - b.y1;
    h.nc = components(img.getPixelComponents());
    switch (img.getPixelDepth()) {
        case OFX::eBitDepthUByte: h.depth = fd::Depth::U8; break;
        case OFX::eBitDepthUShort: h.depth = fd::Depth::U16; break;
        case OFX::eBitDepthHalf: h.depth = fd::Depth::Half; break;
        default: h.depth = fd::Depth::Float;
    }
    h.bottom_up = true;
    return h;
}

}  // namespace

class FlomfyDenoise : public OFX::ImageEffect {
public:
    explicit FlomfyDenoise(OfxImageEffectHandle handle) : ImageEffect(handle) {
        dst_ = fetchClip(kOfxImageEffectOutputClipName);
        src_ = fetchClip(kOfxImageEffectSimpleSourceClipName);
        mask_ = getContext() == OFX::eContextGeneral ? fetchClip(kMaskClip) : nullptr;
        output_ = fetchChoiceParam(kOutput);
        amount_ = fetchDoubleParam(kAmount);
        chroma_ = fetchDoubleParam(kChroma);
        frames_ = fetchIntParam(kFrames);
        tolerance_ = fetchDoubleParam(kTolerance);
        shadow_ = fetchDoubleParam(kShadowLift);
        detail_ = fetchDoubleParam(kDetail);
        sharpen_ = fetchDoubleParam(kSharpen);
        size_ = fetchDoubleParam(kSharpenSize);
        halo_ = fetchDoubleParam(kHalo);
        invert_ = mask_ ? fetchBooleanParam(kInvertMask) : nullptr;
        mix_ = fetchDoubleParam(kMix);
        keep_ = fetchBooleanParam(kKeepFrames);
    }

    void render(const OFX::RenderArguments& args) override;
    bool isIdentity(const OFX::IsIdentityArguments& args, OFX::Clip*& clip, double& time) override;
    void getRegionsOfInterest(const OFX::RegionsOfInterestArguments& args, OFX::RegionOfInterestSetter& rois) override;
    void getFramesNeeded(const OFX::FramesNeededArguments& args, OFX::FramesNeededSetter& frames) override;

private:
    // neighbour offsets fetched at time t: +-max(frames, 1), inside the source clip's frame range.
    // The range is only trusted when t lies in it: some hosts (JOS) report the project's range, and a
    // frame outside it would get no window at all, not even itself. Frames the host can't give are
    // skipped in render.
    void neighbour_range(double t, int& lo, int& hi) {
        int reach = std::max(1, frames_->getValueAtTime(t));
        OfxRangeD r = src_->getFrameRange();
        lo = -reach;
        hi = reach;
        if (r.max >= r.min && t >= r.min - 1e-6 && t <= r.max + 1e-6) {
            lo = std::max(lo, int(std::ceil(r.min - t - 1e-6)));
            hi = std::min(hi, int(std::floor(r.max - t + 1e-6)));
        }
        lo = std::min(lo, 0);
        hi = std::max(hi, 0);
    }

    OFX::Clip *dst_, *src_, *mask_;
    OFX::ChoiceParam* output_;
    OFX::DoubleParam *amount_, *chroma_, *tolerance_, *shadow_, *mix_, *detail_, *sharpen_, *size_, *halo_;
    OFX::IntParam* frames_;
    OFX::BooleanParam* invert_;
    OFX::BooleanParam* keep_;
    std::shared_ptr<fd::FrameCache> cache_;  // frames kept on the GPU between this instance's renders
};

bool FlomfyDenoise::isIdentity(const OFX::IsIdentityArguments& args, OFX::Clip*& clip, double& time) {
    const double t = args.time;
    const bool nothing = amount_->getValueAtTime(t) <= 0 && frames_->getValueAtTime(t) <= 0 &&
                         shadow_->getValueAtTime(t) <= 0 && sharpen_->getValueAtTime(t) <= 0;
    int out = 0;
    output_->getValueAtTime(t, out);
    if (out == 0 && (mix_->getValueAtTime(t) <= 0 || nothing)) {
        clip = src_;
        time = t;
        return true;
    }
    return false;
}

void FlomfyDenoise::getRegionsOfInterest(const OFX::RegionsOfInterestArguments& args,
                                         OFX::RegionOfInterestSetter& rois) {
    // the whole frame: the flow and the noise measurement look at all of it
    OfxRectD rod = src_->getRegionOfDefinition(args.time);
    rois.setRegionOfInterest(*src_, rod);
    if (mask_ && mask_->isConnected()) rois.setRegionOfInterest(*mask_, args.regionOfInterest);
}

void FlomfyDenoise::getFramesNeeded(const OFX::FramesNeededArguments& args, OFX::FramesNeededSetter& frames) {
    int lo, hi;
    neighbour_range(args.time, lo, hi);
    OfxRangeD r;
    r.min = args.time + lo;
    r.max = args.time + hi;
    frames.setFramesNeeded(*src_, r);
}

void FlomfyDenoise::render(const OFX::RenderArguments& args) {
    const double t = args.time;
    std::unique_ptr<fd::timing::Timing> timing;
    if (fd::timing::target()) timing.reset(new fd::timing::Timing("frame " + std::to_string(int(std::lround(t)))));
    std::unique_ptr<OFX::Image> dst(dst_->fetchImage(t));
    std::unique_ptr<OFX::Image> src(src_->fetchImage(t));
    if (!dst || !src) OFX::throwSuiteStatusException(kOfxStatFailed);
    if (src->getPixelDepth() != dst->getPixelDepth() || src->getPixelComponents() != dst->getPixelComponents())
        OFX::throwSuiteStatusException(kOfxStatErrImageFormat);
    const int src_nc = components(src->getPixelComponents());
    if (src_nc != 3 && src_nc != 4) OFX::throwSuiteStatusException(kOfxStatErrImageFormat);  // RGB / RGBA only

    fd::Params P;
    P.amount = float(amount_->getValueAtTime(t));
    P.chroma = float(chroma_->getValueAtTime(t));
    P.frames = frames_->getValueAtTime(t);
    P.motion_tolerance = float(tolerance_->getValueAtTime(t));
    P.shadow_lift = float(shadow_->getValueAtTime(t));
    P.detail = float(detail_->getValueAtTime(t));
    P.sharpen = float(sharpen_->getValueAtTime(t));
    P.sharpen_size = float(size_->getValueAtTime(t));
    P.halo = float(halo_->getValueAtTime(t));
    const float mix = float(mix_->getValueAtTime(t));
    const bool invert = invert_ && invert_->getValueAtTime(t);
    int out_mode = 0;
    output_->getValueAtTime(t, out_mode);

    const OfxRectI bounds = src->getBounds();
    fd::timing::mark("fetch");

    // neighbours: the host's images are held until the denoise is done (the core reads them in place)
    int lo, hi;
    neighbour_range(t, lo, hi);
    std::vector<std::unique_ptr<OFX::Image>> held;
    std::vector<fd::Frame> nb;
    for (int d = lo; d <= hi; ++d) {
        if (d == 0) continue;
        if (abort()) {
            if (timing) timing->cancel();
            return;
        }
        std::unique_ptr<OFX::Image> img(src_->fetchImage(t + d));
        fd::timing::mark("fetch");
        if (!img) continue;
        const OfxRectI b = img->getBounds();
        if (b.x1 != bounds.x1 || b.x2 != bounds.x2 || b.y1 != bounds.y1 || b.y2 != bounds.y2) continue;
        if (img->getPixelDepth() != src->getPixelDepth() || img->getPixelComponents() != src->getPixelComponents())
            continue;
        nb.push_back({d, host_image(*img)});
        held.push_back(std::move(img));
    }

    if (keep_->getValue()) {
        if (!cache_) cache_ = fd::make_frame_cache();
    } else {
        cache_.reset();  // the GPU memory goes back at once
    }
    fd::Img clean = fd::denoise(host_image(*src), nb, P, [this] { return abort(); }, cache_.get());
    if (abort() || clean.v.empty()) {
        if (timing) timing->cancel();
        return;
    }
    held.clear();
    if (timing) {
        timing->note(std::to_string(bounds.x2 - bounds.x1) + "x" + std::to_string(bounds.y2 - bounds.y1) +
                     " frames " + std::to_string(P.frames) + " got " + std::to_string(nb.size()) + " neighbours");
        timing->mark("free");
    }

    std::unique_ptr<OFX::Image> mask;
    if (mask_ && mask_->isConnected()) mask.reset(mask_->fetchImage(t));
    const int mask_nc = mask ? components(mask->getPixelComponents()) : 0;
    if (mask_nc == 0) mask.reset();  // a layout we don't read: as if not connected

    // write the render window
    const OfxRectI win = args.renderWindow;
    const int nc = components(dst->getPixelComponents());
    const OFX::BitDepthEnum depth = dst->getPixelDepth();
    const int w = bounds.x2 - bounds.x1;
    const int y0 = std::max(win.y1, bounds.y1), y1 = std::min(win.y2, bounds.y2);
    fd::parallel_rows(std::max(0, y1 - y0), [&](int rb, int re) {
        for (int y = y0 + rb; y < y0 + re; ++y) {
            for (int x = win.x1; x < win.x2; ++x) {
                if (x < bounds.x1 || x >= bounds.x2) continue;
                void* dp = dst->getPixelAddress(x, y);
                const void* sp = src->getPixelAddress(x, y);
                if (!dp || !sp) continue;
                size_t i = size_t(bounds.y2 - 1 - y) * w + (x - bounds.x1);
                float m = mix;
                if (mask) {
                    const void* mp = mask->getPixelAddress(x, y);
                    float mv = mp ? read_px(mp, mask_nc - 1, mask->getPixelDepth()) : 0.f;
                    m *= invert ? 1.f - mv : mv;
                }
                for (int k = 0; k < std::min(nc, 3); ++k) {
                    float s = read_px(sp, k, depth);
                    float r = s + (clean.ch(k)[i] - s) * m;
                    write_px(dp, k, depth, out_mode == 1 ? s - r : r);
                }
                if (nc == 4) write_px(dp, 3, depth, read_px(sp, 3, depth));
            }
        }
    });
    fd::timing::mark("write");
}

mDeclarePluginFactory(FlomfyDenoiseFactory, {}, {});

void FlomfyDenoiseFactory::describe(OFX::ImageEffectDescriptor& desc) {
    desc.setLabels("FlomfyDenoise", "FlomfyDenoise", "Flomfy Denoise");
    desc.setPluginGrouping("Flomfy");
    desc.setPluginDescription(
        "Removes grain and noise. The frames around each frame are moved onto it (optical flow) and averaged "
        "where they agree; what noise is left is filtered at four scales of detail. The noise is measured from "
        "the plate itself, on the difference to the nearest frame, so texture is not taken for noise.");
    desc.addSupportedContext(OFX::eContextFilter);
    desc.addSupportedContext(OFX::eContextGeneral);
    desc.addSupportedBitDepth(OFX::eBitDepthFloat);
    desc.addSupportedBitDepth(OFX::eBitDepthHalf);  // Flame's native 16-bit float
    desc.addSupportedBitDepth(OFX::eBitDepthUShort);
    desc.addSupportedBitDepth(OFX::eBitDepthUByte);
    desc.setSingleInstance(false);
    desc.setHostFrameThreading(false);
    desc.setSupportsMultiResolution(false);
    desc.setSupportsTiles(false);
    desc.setTemporalClipAccess(true);
    desc.setRenderTwiceAlways(false);
    desc.setSupportsMultipleClipPARs(false);
    desc.setRenderThreadSafety(OFX::eRenderInstanceSafe);
}

void FlomfyDenoiseFactory::describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum context) {
    OFX::ClipDescriptor* src = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    src->addSupportedComponent(OFX::ePixelComponentRGBA);
    src->addSupportedComponent(OFX::ePixelComponentRGB);
    src->setTemporalClipAccess(true);
    src->setSupportsTiles(false);

    OFX::ClipDescriptor* dst = desc.defineClip(kOfxImageEffectOutputClipName);
    dst->addSupportedComponent(OFX::ePixelComponentRGBA);
    dst->addSupportedComponent(OFX::ePixelComponentRGB);
    dst->setSupportsTiles(false);

    if (context == OFX::eContextGeneral) {
        OFX::ClipDescriptor* mask = desc.defineClip(kMaskClip);
        mask->addSupportedComponent(OFX::ePixelComponentAlpha);
        mask->addSupportedComponent(OFX::ePixelComponentRGBA);
        mask->setOptional(true);
        mask->setIsMask(true);
        mask->setSupportsTiles(false);
    }

    OFX::PageParamDescriptor* page = desc.definePageParam("Controls");

    OFX::ChoiceParamDescriptor* output = desc.defineChoiceParam(kOutput);
    output->setLabels("output", "output", "output");
    output->setHint("noise: what is removed (plate minus result).");
    output->appendOption("result");
    output->appendOption("noise");
    output->setDefault(0);
    output->setAnimates(false);
    page->addChild(*output);

    auto dbl = [&](const char* name, const char* label, const char* hint, double def, double lo, double hi,
                   double dlo, double dhi) {
        OFX::DoubleParamDescriptor* p = desc.defineDoubleParam(name);
        p->setLabels(label, label, label);
        p->setHint(hint);
        p->setDefault(def);
        p->setRange(lo, hi);
        p->setDisplayRange(dlo, dhi);
        p->setDoubleType(OFX::eDoubleTypePlain);
        page->addChild(*p);
    };
    dbl(kAmount, "amount",
        "How much of the noise left after the frames are averaged is filtered out (1: what the measured noise "
        "calls for; 0: no filtering, the frames are still averaged).",
        1.0, 0.0, 10.0, 0.0, 4.0);
    dbl(kChroma, "chroma", "How much harder colour noise is filtered than brightness noise.", 1.5, 0.0, 10.0, 0.0, 10.0);

    OFX::IntParamDescriptor* frames = desc.defineIntParam(kFrames);
    frames->setLabels("frames", "frames", "frames");
    frames->setHint("How many frames either side are moved onto each frame and averaged. More: less noise, a "
                    "slower render. 0: nothing averaged (the nearest frames still measure the noise).");
    frames->setDefault(7);
    frames->setRange(0, 15);
    frames->setDisplayRange(0, 15);
    frames->setAnimates(false);
    page->addChild(*frames);

    OFX::BooleanParamDescriptor* keep = desc.defineBooleanParam(kKeepFrames);
    keep->setLabels("keep frames on GPU", "keep frames on GPU", "keep frames on GPU");
    keep->setHint("Faster renders of a sequence: the frames stay on the GPU between frames, so each new frame "
                  "uploads only the one frame it adds. Every frame is still read from the input and checked "
                  "(a hash of its pixels), so a change upstream is never missed. Uses GPU memory: about "
                  "2 x frames + 1 frames of the plate (some 1.2 GB at 4K and frames 7).");
    keep->setDefault(false);
    keep->setAnimates(false);
    keep->setEvaluateOnChange(false);
    page->addChild(*keep);

    dbl(kTolerance, "motion tolerance",
        "How readily a neighbouring frame's pixel is taken as the same picture. Lower: less ghosting where things "
        "move, more noise left there.",
        1.0, 0.05, 5.0, 0.05, 5.0);
    dbl(kShadowLift, "shadow lift",
        "Lowers milky, noise-lifted shadows by what noise clipped at black adds (1: all of it). Leave at 0 for "
        "plates whose blacks are right.",
        0.0, 0.0, 1.0, 0.0, 1.0);
    dbl(kDetail, "detail",
        "Gives back fine detail the filter took for noise where it is sure it is picture: detail that lines up "
        "(edges, hair, threads) or that the nearest frames show too. 1: all of it.",
        0.0, 0.0, 1.0, 0.0, 1.0);
    dbl(kSharpen, "sharpen",
        "Sharpens brightness where the detail stands well above the noise left, so flat areas and leftover grain "
        "are not sharpened.",
        0.0, 0.0, 2.0, 0.0, 2.0);
    dbl(kSharpenSize, "sharpen size",
        "Size of the detail sharpened, in pixels: 1 crisp fine detail, 4 and up larger forms (local contrast).",
        1.0, 0.5, 8.0, 0.5, 8.0);
    dbl(kHalo, "halo",
        "How far sharpened edges may go past the brightest and darkest pixels near them (as a part of their "
        "range). 0: no bright or dark rims.",
        0.1, 0.0, 1.0, 0.0, 1.0);

    if (context == OFX::eContextGeneral) {
        OFX::BooleanParamDescriptor* inv = desc.defineBooleanParam(kInvertMask);
        inv->setLabels("invert mask", "invert mask", "invert mask");
        inv->setDefault(false);
        page->addChild(*inv);
    }
    dbl(kMix, "mix", "Blend between the plate (0) and the result (1).", 1.0, 0.0, 1.0, 0.0, 1.0);
}

OFX::ImageEffect* FlomfyDenoiseFactory::createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) {
    return new FlomfyDenoise(handle);
}

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) {
    static FlomfyDenoiseFactory p(PLUGIN_ID, PLUGIN_VERSION_MAJOR, PLUGIN_VERSION_MINOR);
    ids.push_back(&p);
}
}  // namespace Plugin
}  // namespace OFX
