// Test driver: denoise one frame of a raw clip.
//   fd_cli in.raw out.raw ref_index frames amount chroma motion_tolerance shadow_lift [threads]
// in.raw: int32 n, h, w, then n*h*w*3 float32 (frame, row, column, RGB). out.raw: h*w*3 float32.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>

#include "../src/fd_core.h"
#include "../src/fd_timing.h"
#include <memory>

int main(int argc, char** argv) {
    if (argc < 9) { std::cerr << "usage: fd_cli in.raw out.raw ref frames amount chroma tol shadow [threads [detail sharpen size halo]]\n"; return 2; }
    if (argc > 9 && std::atoi(argv[9]) > 0) fd::set_threads(std::atoi(argv[9]));
    std::ifstream f(argv[1], std::ios::binary);
    int32_t n, h, w;
    f.read((char*)&n, 4); f.read((char*)&h, 4); f.read((char*)&w, 4);
    std::vector<std::vector<float>> frames(n, std::vector<float>(size_t(w) * h * 3));
    for (int i = 0; i < n; ++i) f.read((char*)frames[i].data(), frames[i].size() * 4);
    auto host = [&](int i) {
        fd::HostImage im;
        im.data = frames[i].data();
        im.row_bytes = std::ptrdiff_t(w) * 3 * 4;
        im.w = w; im.h = h; im.nc = 3;
        im.depth = fd::Depth::Float;
        return im;
    };
    int ref = std::atoi(argv[3]);
    fd::Params P;
    P.frames = std::atoi(argv[4]); P.amount = std::atof(argv[5]); P.chroma = std::atof(argv[6]);
    P.motion_tolerance = std::atof(argv[7]); P.shadow_lift = std::atof(argv[8]);
    if (argc > 13) {
        P.detail = std::atof(argv[10]); P.sharpen = std::atof(argv[11]);
        P.sharpen_size = std::atof(argv[12]); P.halo = std::atof(argv[13]);
    }
    std::vector<fd::Frame> nb;
    for (int i = 0; i < n; ++i) if (i != ref) nb.push_back({i - ref, host(i)});
    // FD_CLI_REPEAT=n: denoise n times in this process (the later runs show the time without GPU start-up)
    const char* rep = std::getenv("FD_CLI_REPEAT");
    const int runs = rep ? std::max(1, std::atoi(rep)) : 1;
    fd::Img out;
    for (int run = 0; run < runs; ++run) {
        auto t0 = std::chrono::steady_clock::now();
        {
            std::unique_ptr<fd::timing::Timing> timing;
            if (fd::timing::target()) timing.reset(new fd::timing::Timing("cli"));
            out = fd::denoise(host(ref), nb, P);
        }
        auto t1 = std::chrono::steady_clock::now();
        std::cerr << "denoise " << std::chrono::duration<double>(t1 - t0).count() << " s\n";
    }
    std::vector<float> buf(size_t(w) * h * 3);
    for (size_t p = 0; p < size_t(w) * h; ++p)
        for (int k = 0; k < 3; ++k) buf[p * 3 + k] = out.ch(k)[p];
    std::ofstream o(argv[2], std::ios::binary);
    o.write((char*)buf.data(), buf.size() * 4);
}
