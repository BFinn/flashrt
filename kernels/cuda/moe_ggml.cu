// SPDX-License-Identifier: Apache-2.0
// Routed experts in ggml block layout (see moe_ggml.h). Built in flashrt_gemv (--use_fast_math,
// like the vendored ggml kernels whose vec_dot functions it calls).
#include "common.cuh"
#include "vecdotq.cuh"

#include "kernels/cuda/ggml_gemv.h"
#include "kernels/cuda/moe_ggml.h"
#include "kernels/cuda/pdl.cuh"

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
// Two rows against the same activations in one loop (gate and up): each sum as row_dot's, with
// both rows' loads in flight together
template <ggml_type T>
__device__ __forceinline__ void row_dot2(const uint8_t* ra, const uint8_t* rb, const block_q8_1* y, int ncols, float& a, float& b) {
    constexpr int qk = ggml_cuda_type_traits<T>::qk, qi = ggml_cuda_type_traits<T>::qi, vdr = VecDot<T>::vdr;
    constexpr int lanes_per_block = qi / vdr;
    constexpr int blocks_per_iter = 32 / lanes_per_block;
    const int lane = threadIdx.x & 31, nb = ncols / qk;
    float sa = 0.0f, sb = 0.0f;
    for (int kbx = lane / lanes_per_block; kbx < nb; kbx += blocks_per_iter) {
        const int iqs = vdr * (lane % lanes_per_block);
        const float da = VecDot<T>::dot(ra, y + kbx * (qk / QK8_1), kbx, iqs);
        const float db = VecDot<T>::dot(rb, y + kbx * (qk / QK8_1), kbx, iqs);
        sa += da;
        sb += db;
    }
    a = warp_reduce_sum(sa);
    b = warp_reduce_sum(sb);
}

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

// A Q8_0 row's dot with Q8_1 activations summed as ggml's MMVQ sums it in a launch of T tokens:
// NW = 4 warps (T <= 4) or 2, thread j taking blocks j / 4 + 8 NW i, warp 0 adding the other warps'
// partials in order, then a butterfly. One warp plays it (lane l as threads l + 32 w), so the
// shared expert gives what its own MMVQ launches gave, bit for bit (sw137).
template <int NW>
__device__ __forceinline__ float row_dot_mmvq_q8_0(const uint8_t* row, const block_q8_1* y, int ncols) {
    const int lane = threadIdx.x & 31, nb = ncols / QK8_0, iqs = VDR_Q8_0_Q8_1_MMVQ * (lane % 4);
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        float p = 0.0f;
#pragma unroll 4
        for (int kb = (lane + 32 * w) / 4; kb < nb; kb += 8 * NW) p += VecDot<GGML_TYPE_Q8_0>::dot(row, y + kb, kb, iqs);
        acc = w == 0 ? p : acc + p;
    }
    return warp_reduce_sum(acc);
}
template <ggml_type TS>
__device__ __forceinline__ float shared_dot(const uint8_t* row, const block_q8_1* y, int ncols, int T) {
    if constexpr (TS == GGML_TYPE_Q8_0) return T <= 4 ? row_dot_mmvq_q8_0<4>(row, y, ncols) : row_dot_mmvq_q8_0<2>(row, y, ncols);
    else return row_dot<TS>(row, y, ncols);
}

// The routed entries and, after them, the shared expert as entry TK + t (its own gate, up and
// down tensors, [rows][cols] ggml rows of types TS / TSD): one launch per stage covers both.
template <ggml_type TG, ggml_type TS>
__global__ void __launch_bounds__(kWarps * 32) k_gate_up_sh(const uint8_t* const* hit_ptr, const int32_t* hit_n, int K, int TK,
                                                            const block_q8_1* xq, int n, int xq_row_blocks, int ff, size_t row_g,
                                                            const uint8_t* sg, const uint8_t* su, size_t row_s, float* h) {
    const int e = blockIdx.y;
    const int r = blockIdx.x * kWarps + (threadIdx.x >> 5);
    flashrt::pdl_trigger();
    if (e >= TK && r < ff) {   // sw139: the shared expert's rows into L2 while the router finishes
        flashrt::pdl_prefetch_l2(sg + size_t(r) * row_s, row_s, threadIdx.x & 31, 32);
        flashrt::pdl_prefetch_l2(su + size_t(r) * row_s, row_s, threadIdx.x & 31, 32);
    }
    flashrt::pdl_wait();   // hit_ptr, hit_n (the router), xq after this
    if (r >= ff || (e < TK && e % K >= hit_n[e / K])) return;
    float g, u;
    if (e < TK) {
        const int t = e / K;
        const uint8_t* base = hit_ptr[e];
        const block_q8_1* y = xq + size_t(t) * xq_row_blocks;
        row_dot2<TG>(base + size_t(r) * row_g, base + size_t(ff) * row_g + size_t(r) * row_g, y, n, g, u);
    } else {
        const block_q8_1* y = xq + size_t(e - TK) * xq_row_blocks;
        g = shared_dot<TS>(sg + size_t(r) * row_s, y, n, TK / K);
        u = shared_dot<TS>(su + size_t(r) * row_s, y, n, TK / K);
    }
    if ((threadIdx.x & 31) == 0) h[size_t(e) * ff + r] = g / (1.0f + __expf(-g)) * u;
}

template <ggml_type TD, ggml_type TSD>
__global__ void __launch_bounds__(kWarps * 32) k_down_sh(const uint8_t* const* hit_ptr, const int32_t* hit_n, int K, int TK,
                                                         const block_q8_1* hq, int hq_row_blocks, int n, int ff, size_t down_off,
                                                         size_t row_d, const uint8_t* sd, size_t row_sd, float* yh) {
    const int e = blockIdx.y;
    const int r = blockIdx.x * kWarps + (threadIdx.x >> 5);
    flashrt::pdl_trigger();
    if (e >= TK && r < n) flashrt::pdl_prefetch_l2(sd + size_t(r) * row_sd, row_sd, threadIdx.x & 31, 32);
    flashrt::pdl_wait();   // hq, hit_ptr, hit_n after this
    if (r >= n) return;
    float v;
    if (e < TK) {
        if (e % K >= hit_n[e / K]) return;
        v = row_dot<TD>(hit_ptr[e] + down_off + size_t(r) * row_d, hq + size_t(e) * hq_row_blocks, ff);
    } else {
        v = shared_dot<TSD>(sd + size_t(r) * row_sd, hq + size_t(e) * hq_row_blocks, ff, TK / K);
    }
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
    const size_t TK = size_t(T) * (K + 1);   // room for the shared expert's entries (hits_shared)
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

bool shared_supported(uint32_t ts, uint32_t ts_up, uint32_t tsd) { return ts == ts_up && ts == GGML_TYPE_Q8_0 && tsd == GGML_TYPE_Q8_0; }

void hits_shared(const uint32_t types[3], const uint8_t* const* hit_ptr, const int32_t* hit_n, int K, int T, const float* x, int n,
                 int ff, const Shared& sh, void* scratch, float* yh, cudaStream_t stream, const void* xq_pre) {
    if (!supported(types[0], types[1], types[2]) || !shared_supported(sh.type_gate, sh.type_up, sh.type_down))
        throw std::runtime_error("moe_ggml::hits_shared: unsupported expert types");
    const int64_t row_g = gemv::row_bytes(types[0], n), row_d = gemv::row_bytes(types[2], ff);
    const int64_t row_s = gemv::row_bytes(sh.type_gate, n), row_sd = gemv::row_bytes(sh.type_down, ff);
    if (row_g <= 0 || row_d <= 0 || row_s <= 0 || row_sd <= 0) throw std::runtime_error("moe_ggml::hits_shared: n or ff is not whole blocks");
    const int TK = T * K, NE = TK + T;
    auto up = [](size_t b) { return (b + 255) & ~size_t(255); };
    uint8_t* p = static_cast<uint8_t*>(scratch);
    void* xq = p;
    float* h = reinterpret_cast<float*>(p + up(gemv::q8_1_bytes(n, T)));
    void* hq = reinterpret_cast<uint8_t*>(h) + up(size_t(NE) * ff * sizeof(float));

    if (xq_pre) xq = const_cast<void*>(xq_pre);
    else gemv::quantize_q8_1(x, n, T, xq, stream);
    with_type(types[0], [&](auto tg) {
        flashrt::launch_pdl(flashrt::kPdlMoe, k_gate_up_sh<decltype(tg)::value, GGML_TYPE_Q8_0>, dim3((ff + kWarps - 1) / kWarps, NE), dim3(kWarps * 32), 0,
                            stream, hit_ptr, hit_n, K, TK, static_cast<const block_q8_1*>(xq), n, int(padded(n) / QK8_1), ff, size_t(row_g),
                            static_cast<const uint8_t*>(sh.gate), static_cast<const uint8_t*>(sh.up), size_t(row_s), h);
    });
    gemv::quantize_q8_1(h, ff, NE, hq, stream);
    const size_t down_off = 2 * size_t(ff) * size_t(row_g);
    with_type(types[2], [&](auto td) {
        flashrt::launch_pdl(flashrt::kPdlMoe, k_down_sh<decltype(td)::value, GGML_TYPE_Q8_0>, dim3((n + kWarps - 1) / kWarps, NE), dim3(kWarps * 32), 0, stream,
                            hit_ptr, hit_n, K, TK, static_cast<const block_q8_1*>(hq), int(padded(ff) / QK8_1), n, ff, down_off, size_t(row_d),
                            static_cast<const uint8_t*>(sh.down), size_t(row_sd), yh);
    });
    ck(cudaGetLastError(), "moe_ggml::hits_shared");
}

}  // namespace flashrt::moe_ggml
