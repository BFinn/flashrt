// SPDX-License-Identifier: Apache-2.0
// Routed experts in ggml block layout (see moe_ggml.h). Built in flashrt_gemv (--use_fast_math,
// like the vendored ggml kernels whose vec_dot functions it calls).
#include "common.cuh"
#include "vecdotq.cuh"

#include "kernels/cuda/ggml_gemv.h"
#include "kernels/cuda/moe_ggml.h"

#include <stdexcept>
#include <string>

namespace flashrt::moe_ggml {

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// ggml's vec_dot for a weight type, and the values per call (VDR) its MMVQ uses.
template <ggml_type T>
struct VecDot;
#define FR_VEC_DOT(T, FN, VDR)                                                                                        \
    template <>                                                                                                       \
    struct VecDot<T> {                                                                                                \
        static constexpr int vdr = VDR;                                                                               \
        static __device__ __forceinline__ float dot(const void* vx, const block_q8_1* y, const int& kbx, const int& iqs) { \
            return FN(vx, y, kbx, iqs);                                                                               \
        }                                                                                                             \
    };
FR_VEC_DOT(GGML_TYPE_Q4_0, vec_dot_q4_0_q8_1, VDR_Q4_0_Q8_1_MMVQ)
FR_VEC_DOT(GGML_TYPE_Q5_0, vec_dot_q5_0_q8_1, VDR_Q5_0_Q8_1_MMVQ)
FR_VEC_DOT(GGML_TYPE_Q8_0, vec_dot_q8_0_q8_1, VDR_Q8_0_Q8_1_MMVQ)
FR_VEC_DOT(GGML_TYPE_IQ4_NL, vec_dot_iq4_nl_q8_1, VDR_IQ4_NL_Q8_1_MMVQ)
FR_VEC_DOT(GGML_TYPE_IQ4_XS, vec_dot_iq4_xs_q8_1, VDR_IQ4_XS_Q8_1_MMVQ)
FR_VEC_DOT(GGML_TYPE_Q4_K, vec_dot_q4_K_q8_1, VDR_Q4_K_Q8_1_MMVQ)
FR_VEC_DOT(GGML_TYPE_Q5_K, vec_dot_q5_K_q8_1, VDR_Q5_K_Q8_1_MMVQ)
FR_VEC_DOT(GGML_TYPE_Q6_K, vec_dot_q6_K_q8_1, VDR_Q6_K_Q8_1_MMVQ)
#undef FR_VEC_DOT

// One warp: the dot of one weight row (ncols values) with a Q8_1 activation row; every lane gets
// the sum. The lane-to-(block, offset) assignment is MMVQ's.
template <ggml_type T>
__device__ __forceinline__ float row_dot(const uint8_t* row, const block_q8_1* y, int ncols) {
    constexpr int qk = ggml_cuda_type_traits<T>::qk, qi = ggml_cuda_type_traits<T>::qi, vdr = VecDot<T>::vdr;
    constexpr int lanes_per_block = qi / vdr;
    constexpr int blocks_per_iter = 32 / lanes_per_block;
    static_assert(lanes_per_block >= 1 && 32 % lanes_per_block == 0, "lanes per block");
    const int lane = threadIdx.x & 31, nb = ncols / qk;
    float s = 0.0f;
    for (int kbx = lane / lanes_per_block; kbx < nb; kbx += blocks_per_iter)
        s += VecDot<T>::dot(row, y + kbx * (qk / QK8_1), kbx, vdr * (lane % lanes_per_block));
    return warp_reduce_sum(s);
}

constexpr int kWarps = 4;   // rows per block, one per warp

// h[e][r] = silu(gate_r . x_t) * (up_r . x_t) for entry e = t * K + k (blockIdx.y), row r.
template <ggml_type TG>
__global__ void __launch_bounds__(kWarps * 32) k_gate_up(const uint8_t* const* hit_ptr, const int32_t* hit_n, int K,
                                                         const block_q8_1* xq, int n, int xq_row_blocks, int ff, size_t row_g,
                                                         float* h) {
    const int e = blockIdx.y, t = e / K;
    if (e % K >= hit_n[t]) return;
    const int r = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (r >= ff) return;
    const uint8_t* base = hit_ptr[e];
    const block_q8_1* y = xq + size_t(t) * xq_row_blocks;
    const float g = row_dot<TG>(base + size_t(r) * row_g, y, n);
    const float u = row_dot<TG>(base + size_t(ff) * row_g + size_t(r) * row_g, y, n);
    if ((threadIdx.x & 31) == 0) h[size_t(e) * ff + r] = g / (1.0f + __expf(-g)) * u;
}

// yh[e][r] = down_r . h_e
template <ggml_type TD>
__global__ void __launch_bounds__(kWarps * 32) k_down(const uint8_t* const* hit_ptr, const int32_t* hit_n, int K,
                                                      const block_q8_1* hq, int hq_row_blocks, int n, int ff, size_t down_off,
                                                      size_t row_d, float* yh) {
    const int e = blockIdx.y, t = e / K;
    if (e % K >= hit_n[t]) return;
    const int r = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (r >= n) return;
    const float v = row_dot<TD>(hit_ptr[e] + down_off + size_t(r) * row_d, hq + size_t(e) * hq_row_blocks, ff);
    if ((threadIdx.x & 31) == 0) yh[size_t(e) * n + r] = v;
}

template <class F>
bool with_type(uint32_t t, F&& f) {
    switch (t) {
        case GGML_TYPE_Q4_0: f(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{}); return true;
        case GGML_TYPE_Q5_0: f(std::integral_constant<ggml_type, GGML_TYPE_Q5_0>{}); return true;
        case GGML_TYPE_Q8_0: f(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}); return true;
        case GGML_TYPE_IQ4_NL: f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{}); return true;
        case GGML_TYPE_IQ4_XS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{}); return true;
        case GGML_TYPE_Q4_K: f(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}); return true;
        case GGML_TYPE_Q5_K: f(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{}); return true;
        case GGML_TYPE_Q6_K: f(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{}); return true;
        default: return false;
    }
}

int64_t padded(int64_t ncols) { return GGML_PAD(ncols, MATRIX_ROW_PADDING); }

}  // namespace

bool supported(uint32_t tg, uint32_t tu, uint32_t td) {
    auto noop = [](auto) {};
    return tg == tu && with_type(tg, noop) && with_type(td, noop);
}

size_t scratch_bytes(int n, int ff, int K, int T) {
    const size_t TK = size_t(T) * K;
    auto up = [](size_t b) { return (b + 255) & ~size_t(255); };
    return up(gemv::q8_1_bytes(n, T)) + up(TK * ff * sizeof(float)) + up(gemv::q8_1_bytes(ff, int(TK)));
}

void hits(const uint32_t types[3], const uint8_t* const* hit_ptr, const int32_t* hit_n, int K, int T, const float* x, int n,
          int ff, void* scratch, float* yh, cudaStream_t stream) {
    if (!supported(types[0], types[1], types[2])) throw std::runtime_error("moe_ggml::hits: unsupported expert types");
    const int64_t row_g = gemv::row_bytes(types[0], n), row_d = gemv::row_bytes(types[2], ff);
    if (row_g <= 0 || row_d <= 0) throw std::runtime_error("moe_ggml::hits: n or ff is not whole blocks");
    const int TK = T * K;
    auto up = [](size_t b) { return (b + 255) & ~size_t(255); };
    uint8_t* p = static_cast<uint8_t*>(scratch);
    void* xq = p;
    float* h = reinterpret_cast<float*>(p + up(gemv::q8_1_bytes(n, T)));
    void* hq = reinterpret_cast<uint8_t*>(h) + up(size_t(TK) * ff * sizeof(float));

    gemv::quantize_q8_1(x, n, T, xq, stream);
    with_type(types[0], [&](auto tg) {
        k_gate_up<decltype(tg)::value><<<dim3((ff + kWarps - 1) / kWarps, TK), kWarps * 32, 0, stream>>>(
            hit_ptr, hit_n, K, static_cast<const block_q8_1*>(xq), n, int(padded(n) / QK8_1), ff, size_t(row_g), h);
    });
    gemv::quantize_q8_1(h, ff, TK, hq, stream);
    const size_t down_off = 2 * size_t(ff) * size_t(row_g);
    with_type(types[2], [&](auto td) {
        k_down<decltype(td)::value><<<dim3((n + kWarps - 1) / kWarps, TK), kWarps * 32, 0, stream>>>(
            hit_ptr, hit_n, K, static_cast<const block_q8_1*>(hq), int(padded(ff) / QK8_1), n, ff, down_off, size_t(row_d), yh);
    });
    ck(cudaGetLastError(), "moe_ggml::hits");
}

}  // namespace flashrt::moe_ggml
