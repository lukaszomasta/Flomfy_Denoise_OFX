// Built without CUDA: the GPU path reports itself unavailable and the CPU path runs.
#include "fd_internal.h"

namespace fd {
bool cuda_available(std::string* err) {
    if (err) *err = "built without CUDA";
    return false;
}
class FrameCache {};
std::shared_ptr<FrameCache> make_frame_cache() { return std::make_shared<FrameCache>(); }
bool denoise_cuda(const HostImage&, const std::vector<Frame>&, const Params&, const std::function<bool()>&, Img&,
                  std::string* err, FrameCache*) {
    return cuda_available(err);
}
}  // namespace fd
