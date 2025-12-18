#pragma once

#include <cstdlib>

namespace lfm_prof {

// Enable profiling by setting env var LFM_PROFILE=1
inline bool enabled() {
    static int cached = -1;
    if (cached != -1) return cached != 0;

    const char* v = std::getenv("LFM_PROFILE");
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) {
        cached = 0;
        return false;
    }
    cached = 1;
    return true;
}

// Optional: limit detailed per-microbatch CUDA-event profiling.
// LFM_PROFILE_MAX_STEPS defaults to 4096.
inline int max_detail_steps() {
    const char* v = std::getenv("LFM_PROFILE_MAX_STEPS");
    if (!v || v[0] == '\0') return 4096;
    int x = std::atoi(v);
    return (x <= 0) ? 4096 : x;
}

} // namespace lfm_prof

// Implemented in src/model.cu
void lfm_profile_reset();
void lfm_profile_dump(int world_rank);
