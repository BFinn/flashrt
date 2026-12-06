// SPDX-License-Identifier: Apache-2.0
// Q8_0 mat-vec for one token, as ggml's MMVQ sums it (sw142), for up to three matrices of the same
// row length in one launch: the QSA layer's q, k and v at decode (+0.8%). (For a single matrix
// MMVQ itself is as fast or faster, so matvec_q keeps it.) MMVQ's layout at one token, Q8_0, 2,048-8,192 columns (not its small-K
// case): 4 warps per row, one row per block; thread t takes Q8_0 blocks t / 4 + 32 i, two ints at
// 2 (t % 4); warps 1-3 add their partials into warp 0 in order, then a butterfly. Here the same,
// bit for bit, with the rows of several matrices in one grid, launched as a programmatic
// dependent that loads its weights into registers before it waits (MMVQ waits first). Built in flashrt_gemv (--use_fast_math, as ggml's kernels).
#include "common.cuh"
#include "vecdotq.cuh"

#include "kernels/cuda/ggml_gemv.h"
#include "kernels/cuda/pdl.cuh"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace flashrt::gemv {

namespace {

constexpr int kQ8vWarps = 4, kQ8vMaxIt = 8;   // up to 32 * 32 * 8 = 8,192 columns

struct Q8vArgs {
    const block_q8_0* w[3];
    float* y[3];
    int end[3];   // rows of matrices 0..m, cumulative
    int n;
};

__global__ void __launch_bounds__(32 * kQ8vWarps) k_q8v(Q8vArgs a, const block_q8_1* __restrict__ xq, int nb) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // the matrix by selects: indexing the parameter arrays with a runtime index copies them to
    // local memory
    int row = blockIdx.x;
    const bool m1 = a.n > 1 && row >= a.end[0], m2 = a.n > 2 && row >= a.end[1];
    const block_q8_0* w = m2 ? a.w[2] : m1 ? a.w[1] : a.w[0];
    float* y = m2 ? a.y[2] : m1 ? a.y[1] : a.y[0];
    row -= m2 ? a.end[1] : m1 ? a.end[0] : 0;
    const block_q8_0* wr = w + size_t(row) * nb;
    const int iqs = VDR_Q8_0_Q8_1_MMVQ * (tid % 4);
    int v[kQ8vMaxIt][VDR_Q8_0_Q8_1_MMVQ];
    float d0[kQ8vMaxIt];
#pragma unroll
    for (int it = 0; it < kQ8vMaxIt; ++it) {   // the weights: nothing in the step writes them
        const int kbx = tid / 4 + 32 * it;
        if (kbx < nb) {
#pragma unroll
            for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) v[it][i] = get_int_b2(wr[kbx].qs, iqs + i);
            d0[it] = __half2float(wr[kbx].d);
        }
    }
    // no early trigger: the grid runs in waves, and a dependent started at once takes the slots the
    // later waves need (sw142: -0.3% with it on q, k, v; -1.4% on the single products)
    pdl_wait();   // xq after this
    float tmp = 0.0f;
#pragma unroll
    for (int it = 0; it < kQ8vMaxIt; ++it) {
        const int kbx = tid / 4 + 32 * it;
        if (kbx < nb) {
            int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
            for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) u[i] = get_int_b4(xq[kbx].qs, iqs + i);
            tmp += vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v[it], u, d0[it], __low2float(xq[kbx].ds));
        }
    }
    __shared__ float part[kQ8vWarps - 1][32];
    if (warp > 0) part[warp - 1][lane] = tmp;
    __syncthreads();
    if (warp > 0) return;
#pragma unroll
    for (int l = 0; l < kQ8vWarps - 1; ++l) tmp += part[l][lane];
    tmp = warp_reduce_sum<32>(tmp);
    if (lane == 0) y[row] = tmp;
}

}  // namespace

bool q8_0_vec_ok(int64_t ncols) {
    const int64_t nb = ncols / QK8_0;
    // MMVQ's small-K case (nb < 32) lays rows out differently; beyond 8 iterations: not covered
    return ncols % QK8_0 == 0 && nb >= 32 && nb <= 32 * kQ8vMaxIt;
}

void matvec_q8_0_multi(int n, const void* const* W, float* const* y, const int64_t* nrows, const void* xq, int64_t ncols,
                       cudaStream_t stream) {
    if (n < 1 || n > 3 || !q8_0_vec_ok(ncols)) throw std::runtime_error("matvec_q8_0_multi: unsupported shape");
    Q8vArgs a{};
    int64_t total = 0;
    for (int i = 0; i < n; ++i) {
        a.w[i] = static_cast<const block_q8_0*>(W[i]);
        a.y[i] = y[i];
        total += nrows[i];
        a.end[i] = int(total);
    }
    a.n = n;
    launch_pdl(kPdlQ8v, k_q8v, dim3(unsigned(total)), dim3(32 * kQ8vWarps), 0, stream, a, static_cast<const block_q8_1*>(xq),
               int(ncols / QK8_0));
}

}  // namespace flashrt::gemv
