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

struct FlowLuma {
    float lo, hi;
    int scale;
};
FlowLuma flow_setup(const Img& ref);

Img denoise_cpu(const Img& ref, const std::vector<Neighbour>& nb, const Params& p,
                const std::function<bool()>& cancelled);

// CUDA path (fd_cuda.cu). False when there is no usable GPU (err says why); then the CPU path runs.
bool cuda_available(std::string* err);
bool denoise_cuda(const Img& ref, const std::vector<Neighbour>& nb, const Params& p,
                  const std::function<bool()>& cancelled, Img& out, std::string* err);

}  // namespace fd
