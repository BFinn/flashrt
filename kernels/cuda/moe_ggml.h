// SPDX-License-Identifier: Apache-2.0
// Routed experts in ggml's own block layout on the GPU (decode and verify windows), for expert
// types other than flashrt's planar Q2_0: Unsloth's Qwen4-35B-A3B UD-IQ4_XS keeps gate/up IQ4_XS
// and down Q4_K.
//
// An expert blob is gate | up | down, each [rows][cols] with contiguous ggml-block rows (gate and
// up [ff][n], down [n][ff]); it is a cache slot in VRAM or a blob of the host arena in mapped
// memory (read over PCIe). The dot products are ggml's vec_dot_*_q8_1 (vendored, MIT) against
// Q8_1-quantized activations, as ggml's MMVQ does.
//
// Entry e = t * K + k of a window's hit list (hit_ptr[e], k < hit_n[t]) gets
// yh[e][0..n) = down(silu(gate x_t) * (up x_t)); entries past hit_n[t] are skipped and their yh
// rows left as they were (the combine reads only k < hit_n[t]).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace flashrt::moe_ggml {

// gate and up must share a type; each of the three in Q4_0, Q5_0, Q8_0, IQ4_NL, IQ4_XS, Q4_K,
// Q5_K, Q6_K. n and ff must be whole blocks of their types.
bool supported(uint32_t type_gate, uint32_t type_up, uint32_t type_down);

// Device scratch for one call of T tokens with top-K experts.
size_t scratch_bytes(int n, int ff, int K, int T);

// types = {gate, up, down} ggml ids; x is [T][n] F32; yh is [T * K][n] F32. Enqueued on stream.
void hits(const uint32_t types[3], const uint8_t* const* hit_ptr, const int32_t* hit_n, int K, int T, const float* x, int n,
          int ff, void* scratch, float* yh, cudaStream_t stream);

}  // namespace flashrt::moe_ggml
