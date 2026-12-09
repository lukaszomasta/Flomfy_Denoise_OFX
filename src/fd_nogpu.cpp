// Built without a GPU path: it reports itself unavailable and the CPU path runs.
#include "fd_internal.h"

namespace fd {
bool gpu_available(std::string* err) {
    if (err) *err = "built without a GPU path";
    return false;
}
class FrameCache {};
std::shared_ptr<FrameCache> make_frame_cache() { return std::make_shared<FrameCache>(); }
bool denoise_gpu(const HostImage&, const std::vector<Frame>&, const Params&, const std::function<bool()>&, Img&,
                  std::string* err, FrameCache*) {
    return gpu_available(err);
}
}  // namespace fd
