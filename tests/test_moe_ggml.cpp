// SPDX-License-Identifier: Apache-2.0
// The GPU expert path for ggml-layout experts (kernels/cuda/moe_ggml) against a double-precision
// reference on the same blobs, dequantized by ggml's own converters (gemv::dequantize).
//
// Types: IQ4_XS gate/up with Q4_K down (Unsloth's Qwen4-35B-A3B UD-IQ4_XS) and Q8_0 throughout
// (the MTP head's GGUF), at Qwen4-35B-A3B's shape (n 2048, ff 512, top-8). The blocks are random
// bytes with their fp16 scales replaced by small finite values, so every code is exercised. A
// window of T tokens, each with its own hit list of which only the first hit_n are computed;
// entries past hit_n must be left untouched. The Q8_1 activation rounding (x, then the hidden
// rows) gives about 1% relative error; the tolerance is 3% of the output norm per entry.
#include "core/formats.hpp"
#include "kernels/cuda/ggml_gemv.h"
#include "kernels/cuda/moe_ggml.h"
#include "tests/cuda_check.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace flashrt;

namespace {

uint16_t half_bits(float v) {
    const __half h = __float2half(v);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

// Random blocks of type t (rows x cols), with the fp16 scale fields set to finite values.
std::vector<uint8_t> random_mat(uint32_t t, int rows, int cols, std::mt19937& rng) {
    const ggml_type::BlockInfo bi = ggml_type::block_info(t);
    const size_t nb = size_t(rows) * cols / bi.elems;
    std::vector<uint8_t> m(nb * bi.bytes);
    for (auto& b : m) b = uint8_t(rng());
    std::uniform_real_distribution<float> d(0.002f, 0.02f);
    for (size_t i = 0; i < nb; ++i) {
        uint8_t* blk = m.data() + i * bi.bytes;
        const uint16_t s0 = half_bits(d(rng)), s1 = half_bits(d(rng) * 0.5f);
        std::memcpy(blk, &s0, 2);                                   // d (IQ4_XS, Q8_0) or dm.x (Q4_K)
        if (t == ggml_type::kQ4_K) std::memcpy(blk + 2, &s1, 2);    // dm.y (dmin)
    }
    return m;
}

int run(uint32_t tg, uint32_t td, const char* label) {
    const int n = 2048, ff = 512, K = 8, T = 3, n_exp = 12;
    std::mt19937 rng(1234 + tg * 7 + td);
    const uint64_t sg = ggml_type::row_bytes(tg, n) * ff, sd = ggml_type::row_bytes(td, ff) * n;
    const size_t blob = 2 * sg + sd;

    // n_exp expert blobs, back to back, on the device (+ the kernels' tail pad)
    std::vector<uint8_t> host(n_exp * blob);
    for (int e = 0; e < n_exp; ++e) {
        auto g = random_mat(tg, ff, n, rng), u = random_mat(tg, ff, n, rng), d = random_mat(td, n, ff, rng);
        std::memcpy(host.data() + e * blob, g.data(), sg);
        std::memcpy(host.data() + e * blob + sg, u.data(), sg);
        std::memcpy(host.data() + e * blob + 2 * sg, d.data(), sd);
    }
    uint8_t* d_blobs;
    CUDA_CHECK(cudaMalloc(&d_blobs, host.size() + gemv::kWeightTailPad));
    CUDA_CHECK(cudaMemset(d_blobs, 0, host.size() + gemv::kWeightTailPad));
    CUDA_CHECK(cudaMemcpy(d_blobs, host.data(), host.size(), cudaMemcpyHostToDevice));

    // dequantized reference weights
    std::vector<std::vector<float>> wg(n_exp), wu(n_exp), wd(n_exp);
    float* d_f;
    CUDA_CHECK(cudaMalloc(&d_f, size_t(n) * ff * 4));
    for (int e = 0; e < n_exp; ++e) {
        std::vector<float>* dst[3] = {&wg[e], &wu[e], &wd[e]};
        const size_t off[3] = {0, sg, 2 * sg};
        const uint32_t ty[3] = {tg, tg, td};
        for (int k = 0; k < 3; ++k) {
            gemv::dequantize(ty[k], d_blobs + e * blob + off[k], d_f, int64_t(n) * ff, nullptr);
            dst[k]->resize(size_t(n) * ff);
            CUDA_CHECK(cudaMemcpy(dst[k]->data(), d_f, size_t(n) * ff * 4, cudaMemcpyDeviceToHost));
        }
    }

    // a window: token t's hit list (expert ids), of which the first hit_n[t] are live
    std::vector<int> ids(T * K);
    for (auto& i : ids) i = int(rng() % n_exp);
    const int hn[T] = {K, 5, 1};
    std::vector<const uint8_t*> ptrs(T * K);
    for (int i = 0; i < T * K; ++i) ptrs[i] = d_blobs + ids[i] * blob;
    std::vector<float> x(size_t(T) * n);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x) v = nd(rng);

    const uint8_t** d_ptr;
    int32_t* d_hn;
    float *d_x, *d_yh;
    void* d_scr;
    CUDA_CHECK(cudaMalloc(&d_ptr, ptrs.size() * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_hn, sizeof(hn)));
    CUDA_CHECK(cudaMalloc(&d_x, x.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_yh, size_t(T) * K * n * 4));
    CUDA_CHECK(cudaMalloc(&d_scr, moe_ggml::scratch_bytes(n, ff, K, T)));
    CUDA_CHECK(cudaMemcpy(d_ptr, ptrs.data(), ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hn, hn, sizeof(hn), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    const float sentinel = 12345.0f;
    {
        std::vector<float> s(size_t(T) * K * n, sentinel);
        CUDA_CHECK(cudaMemcpy(d_yh, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
    }
    const uint32_t types[3] = {tg, tg, td};
    moe_ggml::hits(types, d_ptr, d_hn, K, T, d_x, n, ff, d_scr, d_yh, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> yh(size_t(T) * K * n);
    CUDA_CHECK(cudaMemcpy(yh.data(), d_yh, yh.size() * 4, cudaMemcpyDeviceToHost));

    int bad = 0;
    double worst = 0;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const float* y = yh.data() + (size_t(t) * K + k) * n;
            if (k >= hn[t]) {   // skipped: untouched
                for (int r = 0; r < n; ++r)
                    if (y[r] != sentinel) { ++bad; break; }
                continue;
            }
            const int e = ids[t * K + k];
            std::vector<double> h(ff);
            for (int r = 0; r < ff; ++r) {
                double g = 0, u = 0;
                for (int j = 0; j < n; ++j) {
                    g += double(wg[e][size_t(r) * n + j]) * x[size_t(t) * n + j];
                    u += double(wu[e][size_t(r) * n + j]) * x[size_t(t) * n + j];
                }
                h[r] = g / (1.0 + std::exp(-g)) * u;
            }
            double num = 0, den = 0;
            for (int r = 0; r < n; ++r) {
                double ref = 0;
                for (int j = 0; j < ff; ++j) ref += double(wd[e][size_t(r) * ff + j]) * h[j];
                num += (y[r] - ref) * (y[r] - ref);
                den += ref * ref;
            }
            const double rel = std::sqrt(num / std::max(den, 1e-30));
            worst = std::max(worst, rel);
            if (!(rel < 0.03)) ++bad;
        }
    std::printf("%s: worst relative error %.4f, %d bad entries\n", label, worst, bad);
    cudaFree(d_blobs);
    cudaFree(d_f);
    cudaFree(d_ptr);
    cudaFree(d_hn);
    cudaFree(d_x);
    cudaFree(d_yh);
    cudaFree(d_scr);
    return bad ? 1 : 0;
}

}  // namespace

int main() {
    int rc = 0;
    rc |= run(ggml_type::kIQ4_XS, ggml_type::kQ4_K, "IQ4_XS gate/up, Q4_K down");
    rc |= run(ggml_type::kQ8_0, ggml_type::kQ8_0, "Q8_0");
    std::printf(rc ? "FAIL\n" : "PASS\n");
    return rc;
}
