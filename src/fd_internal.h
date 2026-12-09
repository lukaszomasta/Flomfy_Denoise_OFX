// Shared between the CPU (fd_core.cpp) and CUDA (fd_cuda.cu) paths: constants and the host-side statistics.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "fd_core.h"

namespace fd {

constexpr int FLOW_MAX_SIDE = 2200;
constexpr int FLOW_ITERS = 4;
constexpr float FLOW_WINDOW = 2.5f;
constexpr float FLOW_SMOOTH = 1.5f;
constexpr int BANDS = 12;
constexpr int SCALES = 4;
constexpr int MATCH_BOX = 2;
constexpr float WHITE_SCALE[4] = {0.8906f, 0.2008f, 0.0856f, 0.0415f};
constexpr float QUIET_RATIO = 0.583f;
constexpr float CUBIC_A = -0.75f;     // frames are moved onto the reference with cubic convolution
// detail recovery / sharpening (see denoise.py)
constexpr float AGREE_FLOOR = 0.5f;
constexpr float COH_LO = 0.3f, COH_HI = 0.7f;
constexpr float SHARPEN_SNR = 4.f;
constexpr float UNCLIP_FLOOR = 0.002f;  // shadow lift: values below this many sigma are lowered as one there

inline float sharpen_weight(float size, int level) {
    const float centre = std::log2(std::max(size, 0.5f));
    const float d = (level - centre) / 0.75f;
    return std::exp(-0.5f * d * d);
}
inline int halo_radius(float size) { return std::max(1, int(std::floor(size + 0.5f))); }

struct Bands {
    float edges[BANDS + 1];
    float centres[BANDS];
};
enum Stat { MEDIAN, MAD, LOW };

Bands band_edges(const Img& luma);
// per band and channel `stat` of values over valid pixels: (BANDS x C), row-major
std::vector<float> band_profile(const Img& values, const Img& luma, const Bands& b, Stat stat,
                                const std::vector<uint8_t>* valid = nullptr);
std::vector<float> gauss(float sigma);

// A neighbouring frame for the CPU path: its offset and its RGB planes.
struct Neighbour {
    int offset;
    const Img* rgb;
};

// The noise statistics look at up to ~400k pixels in each brightness band: which ones (pixel indices,
// band by band; `valid` leaves some out). The GPU path gathers the values there and downloads only those.
struct Samples {
    std::vector<uint32_t> index;      // band 0's pixels, then band 1's ...
    size_t start[BANDS + 1] = {};      // band b: index[start[b] .. start[b + 1])
};
Samples band_samples(const Img& luma, const Bands& b, const std::vector<uint8_t>* valid = nullptr);
// `stat` per band and channel from values gathered at the samples: channel k's at vals[k * index.size()].
std::vector<float> profile_from_samples(const float* vals, int C, const Samples& s, Stat stat);

struct FlowLuma {
    float lo, hi;
    int scale;
};
FlowLuma flow_setup(const Img& luma);  // luma: the reference's channel mean

Img denoise_cpu(const Img& ref, const std::vector<Neighbour>& nb, const Params& p,
                const std::function<bool()>& cancelled);

// The GPU path: one file per platform provides these (fd_cuda.cu: CUDA on Linux / Windows; fd_metal.mm: Metal
// on macOS; fd_nocuda.cpp: none). False when there is no usable GPU (err says why); then the CPU path runs.
// The FrameCache class (fd_core.h) is defined by the same file.
bool gpu_available(std::string* err);
bool denoise_gpu(const HostImage& ref, const std::vector<Frame>& nb, const Params& p,
                 const std::function<bool()>& cancelled, Img& out, std::string* err, FrameCache* cache);

}  // namespace fd
