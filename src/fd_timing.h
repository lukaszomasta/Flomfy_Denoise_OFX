// Per-stage render timing, off unless FLOMFY_DENOISE_TIMING is set: "1" prints one line per render to
// stderr, any other value is a file the lines are appended to (for hosts whose stderr is hidden).
// The plugin opens a Timing for a render; the core marks stages on the same thread (mark() adds the time
// since the previous mark to that stage). The GPU path synchronises before marking, only while timing.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace fd {
namespace timing {

inline const char* target() {
    static const char* t = [] {
        const char* v = std::getenv("FLOMFY_DENOISE_TIMING");
        return (v && *v && std::string(v) != "0") ? v : nullptr;
    }();
    return t;
}

class Timing {
public:
    using Clock = std::chrono::steady_clock;
    explicit Timing(std::string label) : label_(std::move(label)), start_(Clock::now()), last_(start_) {
        prev_ = current();
        current() = this;
    }
    ~Timing() {
        current() = prev_;
        if (done_) return;
        std::string line = "[FlomfyDenoise] " + label_;
        char buf[64];
        std::snprintf(buf, sizeof buf, " total %.3f s |", secs(start_, Clock::now()));
        line += buf;
        for (const auto& s : stages_) {
            std::snprintf(buf, sizeof buf, " %s %.3f", s.first.c_str(), s.second);
            line += buf;
        }
        for (const auto& n : notes_) line += " | " + n;
        emit(line);
    }
    void mark(const std::string& stage) {
        const auto now = Clock::now();
        const double d = secs(last_, now);
        last_ = now;
        for (auto& s : stages_)
            if (s.first == stage) { s.second += d; return; }
        stages_.emplace_back(stage, d);
    }
    void note(const std::string& n) { notes_.push_back(n); }
    void cancel() { done_ = true; }  // aborted renders print nothing

    static Timing*& current() {
        thread_local Timing* t = nullptr;
        return t;
    }

private:
    static double secs(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    }
    static void emit(const std::string& line) {
        static std::mutex m;
        std::lock_guard<std::mutex> lock(m);
        const char* t = target();
        if (!t) return;
        if (std::string(t) == "1") {
            std::fprintf(stderr, "%s\n", line.c_str());
            std::fflush(stderr);
        } else if (FILE* f = std::fopen(t, "a")) {
            std::fprintf(f, "%s\n", line.c_str());
            std::fclose(f);
        }
    }
    std::string label_;
    Clock::time_point start_, last_;
    std::vector<std::pair<std::string, double>> stages_;
    std::vector<std::string> notes_;
    Timing* prev_ = nullptr;
    bool done_ = false;
};

inline bool active() { return Timing::current() != nullptr; }
inline void mark(const std::string& stage) {
    if (Timing* t = Timing::current()) t->mark(stage);
}
inline void note(const std::string& n) {
    if (Timing* t = Timing::current()) t->note(n);
}

}  // namespace timing
}  // namespace fd
