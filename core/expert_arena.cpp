// SPDX-License-Identifier: Apache-2.0
#include "core/expert_arena.hpp"

#include <cstdlib>
#include <cstring>

namespace flashrt {

ExpertArena arena_alloc(int n_layer, int n_expert, size_t blob_bytes, PageMode mode, int touch_threads) {
    ExpertArena a;
    a.blob_bytes = blob_bytes;
    a.stride = (blob_bytes + 4095) & ~size_t(4095);
    a.n_layer = n_layer;
    a.n_expert = n_expert;
    // FLASHRT_ARENA_PAGES=4k|thp overrides the caller's choice. The engine and tools ask for 4 KiB
    // pages since sw139: with THP defrag "madvise", faulting a 38 GB MADV_HUGEPAGE arena in compacts
    // memory synchronously, and Flash-Next's start took host and user-slice memory pressure to
    // ~50% (systemd-oomd acts at 60% held 20 s); with 4 KiB pages 0.0%, and decode no slower.
    if (const char* e = std::getenv("FLASHRT_ARENA_PAGES")) {
        if (!std::strcmp(e, "4k")) mode = PageMode::Default;
        else if (!std::strcmp(e, "thp")) mode = PageMode::THP;
    }
    a.buf = host_alloc(a.total_bytes(), mode, touch_threads);
    return a;
}

void arena_free(ExpertArena& a) {
    host_free(a.buf);
    a = ExpertArena{};
}

}  // namespace flashrt
