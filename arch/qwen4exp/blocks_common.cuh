// SPDX-License-Identifier: Apache-2.0
// Semantics follow llama.cpp's qwen4exp graph (src/models/qwen4exp.cpp, MIT); the kernels
// are written for flashrt.
// What the qwen4exp block files (blocks.cu, hc.cu, gdn.cu, qsa.cu, moe_ref.cu, ple.cu) share.
// Internal: the public interface is blocks.hpp.
#pragma once

#include "arch/qwen4exp/blocks.hpp"
#include "kernels/cuda/pdl.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace flashrt::qwen4exp {

namespace {

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// block-wide sum; every thread gets it
inline __device__ float block_sum(float v) {
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    v = threadIdx.x < nw ? red[threadIdx.x] : 0.0f;
    if (warp == 0)
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (threadIdx.x == 0) red[0] = v;
    __syncthreads();
    const float r = red[0];
    __syncthreads();
    return r;
}

// The fast-math division of ggml's kernels (built with --use_fast_math: div.approx.ftz), for
// kernels here that must give their results bit for bit
inline __device__ float div_fm(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// ggml's Q8_1 activation block (36 bytes): fp16 d and sum, 32 int8 codes
struct Q81 {
    __half2 ds;
    int8_t qs[32];
};

// One Q8_1 block from the 32 lanes' values (lane i: element i), as ggml's quantize_q8_1 (built
// with fast math: div_fm) bit for bit
inline __device__ void store_q81(Q81& b, float xi) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    const float d = div_fm(amax, 127.0f);
    const int lane = threadIdx.x & 31;
    b.qs[lane] = amax == 0.0f ? 0 : int8_t(roundf(div_fm(xi, d)));
    if (lane == 0) b.ds = make_half2(__float2half(d), __float2half(sum));
}

// Hints the bytes [p, p + bytes) into L2, one 128-byte line per step, spread over `nthreads`
// threads (this one is `tid`): a kernel with slack prefetches the weights of a later product.
inline __device__ void l2_prefetch(const void* p, size_t bytes, int tid, int nthreads) {
    const char* b = static_cast<const char*>(p);
    for (size_t off = size_t(tid) * 128; off < bytes; off += size_t(nthreads) * 128)
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(b + off));
}

}  // namespace

// Rewinds a history of H rows (oldest first, C values each) after a call of inputs to its first
// n: row j = row j + n of [old history ; the call's inputs] (gdn.cu; the PLE conv history too).
void hist_rewind(cudaStream_t stream, float* hist, const float* old, const float* rows, int H, int C, int n);

}  // namespace flashrt::qwen4exp
