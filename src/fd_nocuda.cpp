// Built without CUDA: the GPU path reports itself unavailable and the CPU path runs.
#include "fd_internal.h"

namespace fd {
bool cuda_available(std::string* err) {
    if (err) *err = "built without CUDA";
    return false;
}
bool denoise_cuda(const Img&, const std::vector<Neighbour>&, const Params&, const std::function<bool()>&, Img&,
                  std::string* err) {
    return cuda_available(err);
}
}  // namespace fd
