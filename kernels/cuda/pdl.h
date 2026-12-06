// SPDX-License-Identifier: Apache-2.0
// The switch for the dependent launches of pdl.cuh (sw139), usable from host-only code.
#pragma once

#include <atomic>
#include <cstdlib>

namespace flashrt {

// -1: not read yet; FLASHRT_PDL sets the start; set_pdl_enabled flips it (fr_bench --pdl-ab:
// the captured graphs must be dropped too, they keep the launches they were captured with)
inline std::atomic<int>& pdl_state() {
    static std::atomic<int> s{-1};
    return s;
}
inline bool pdl_enabled() {
    int v = pdl_state().load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("FLASHRT_PDL");
        v = (e && e[0] == '0') ? 0 : 1;
        pdl_state().store(v, std::memory_order_relaxed);
    }
    return v != 0;
}
inline void set_pdl_enabled(bool on) { pdl_state().store(on ? 1 : 0, std::memory_order_relaxed); }

// Kernel families (FLASHRT_PDL_MASK, default all): which launch as dependents
enum PdlFamily : unsigned { kPdlHc = 1, kPdlGdn = 2, kPdlCombine = 4, kPdlAttn = 8, kPdlMoe = 16, kPdlQ8v = 32 };
inline unsigned pdl_mask() {
    static const unsigned m = [] {
        const char* e = std::getenv("FLASHRT_PDL_MASK");
        return e && *e ? unsigned(std::strtoul(e, nullptr, 0)) : 0xffffffffu;
    }();
    return m;
}
inline bool pdl_enabled(unsigned family) { return pdl_enabled() && (pdl_mask() & family) != 0; }

// sw140: the arm of an in-process A/B (fr_bench --exp-ab flips it between windows; the graphs are
// captured again): code under test takes its new path only while exp_arm() is true. Outside fr_bench
// it stays true. Current users: the QSA q, k, v in one launch at decode (qsa.cu, FLASHRT_Q8V_QKV=0 off),
// the GDN conv + delta rule in one launch (gdn.cu, FLASHRT_GDN_FUSED=0 off), attention in halves and
// Flash-Next's 2 x 6 heads for windows (qsa.cu, FLASHRT_ATTN_HALF=0, FLASHRT_ATTN_SPLIT12=0); to A/B one,
// turn the others off.
inline std::atomic<int>& exp_arm_state() {
    static std::atomic<int> s{1};
    return s;
}
inline bool exp_arm() { return exp_arm_state().load(std::memory_order_relaxed) != 0; }
inline void set_exp_arm(bool on) { exp_arm_state().store(on ? 1 : 0, std::memory_order_relaxed); }

}  // namespace flashrt
