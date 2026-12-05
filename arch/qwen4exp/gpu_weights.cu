// SPDX-License-Identifier: Apache-2.0
#include "arch/qwen4exp/gpu_weights.hpp"

#include "core/gguf.hpp"
#include "core/scope.hpp"
#include "kernels/cuda/ggml_gemv.h"
#include "kernels/cuda/q3r.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace flashrt::qwen4exp {

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

size_t slot_bytes(size_t bytes) { return (bytes + gemv::kWeightTailPad + 255) & ~size_t(255); }

// Tall Q3_K matrices (>= 4096 rows, K <= 4096: attn_gate, attn_qkv, attn_q) are converted in
// place to Q3R (kernels/cuda/q3r.h), where it is 1.5x faster than ggml's MMVQ. Short or wide
// ones (ssm_out, the shared experts, attn_k/v) stay ggml Q3_K, which is faster there
// (bench/results/2026-09-28-sw16-q3r); so does the token embedding (read one row at a time).
bool q3r_eligible(const GgufTensor& t) {
    return t.type == ggml_type::kQ3_K && t.name != "token_embd.weight" && t.dims.size() == 2 && t.dims[0] % 256 == 0 &&
           t.dims[0] <= 4096 && t.dims[1] >= 4096;
}
// The token embedding is read one row per token, so it lives in pinned mapped host memory (the
// GPU reads its rows over PCIe) and its 260 MB of VRAM go to the expert cache.
bool host_resident(const GgufTensor& t) { return t.name == "token_embd.weight"; }

// The layers' hyper-connection down and up matrices (BF16, 1.26 GB in all) are read in full every
// decode token; as Q8P they take half the bytes and half the VRAM. The down matrices convert at no
// measurable KLD cost, the up ones cost +0.0011 (sw67), so the default is down only.
// FLASHRT_HC_Q8: down (default), 1 both, up, 0 neither.
int hc_q8_mode() {   // bit 0: down, bit 1: up
    static const int m = [] {
        const char* e = std::getenv("FLASHRT_HC_Q8");
        const std::string v = e ? e : "down";
        return v == "1" ? 3 : v == "down" ? 1 : v == "up" ? 2 : 0;
    }();
    return m;
}
bool hc_q8_eligible(const GgufTensor& t) {
    auto ends = [&](const char* suf) {
        const std::string sfx(suf);
        return t.name.size() > sfx.size() && t.name.compare(t.name.size() - sfx.size(), sfx.size(), sfx) == 0;
    };
    const int m = hc_q8_mode();
    return m && t.type == ggml_type::kBF16 && t.dims.size() == 2 && t.dims[0] % 32 == 0 && t.name.rfind("blk.", 0) == 0 &&
           (((m & 1) && (ends(".hc_attn_down.weight") || ends(".hc_ffn_down.weight"))) ||
            ((m & 2) && (ends(".hc_attn_up.weight") || ends(".hc_ffn_up.weight"))));
}
size_t q8p_bytes(const GgufTensor& t) { return size_t(t.dims[0]) * t.dims[1] * 17 / 16; }   // int8 values + an fp16 scale per 32

size_t tensor_slot(const GgufTensor& t, bool q3r_on) {
    size_t b = t.bytes;
    if (q3r_on && q3r_eligible(t)) b = std::max(b, q3r::bytes(t.dims[1], t.dims[0]));
    if (hc_q8_eligible(t)) b = q8p_bytes(t);
    return slot_bytes(b);
}

// BF16 -> Q8P (Q8_0's quantization: d = amax / 127, q = round(x / d)); one warp per 32 values
__global__ void k_bf16_to_q8p(const uint16_t* in, int8_t* q, __half* d, size_t n_blocks) {
    const size_t w = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= n_blocks) return;
    const float v = __uint_as_float(uint32_t(in[w * 32 + lane]) << 16);
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    const float dd = amax / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
    q[w * 32 + lane] = int8_t(roundf(v * id));
    if (lane == 0) d[w] = __float2half(dd);
}

}  // namespace

GpuWeights::~GpuWeights() {
    if (base_) cudaFree(base_);
    for (void* h : host_bufs_) cudaFreeHost(h);
}

void GpuWeights::load(const Gguf& g, const WeightPlan& plan, bool q3r_on) {
    const auto t0 = std::chrono::steady_clock::now();
    total_ = 0;
    for (const Placement& p : plan.tensors)
        if (p.tier == Tier::VramDense && !host_resident(*p.tensor)) total_ += tensor_slot(*p.tensor, q3r_on);
    ck(cudaMalloc(&base_, total_), "cudaMalloc dense weights");
    ck(cudaMemset(base_, 0, total_), "cudaMemset dense weights");

    constexpr size_t kStage = size_t(64) << 20;
    void* stage[2] = {nullptr, nullptr};
    cudaStream_t st = nullptr;
    cudaEvent_t done[2] = {nullptr, nullptr};
    void *hc_tmp = nullptr, *q3r_tmp = nullptr;
    // freed on every path; a failed read must not leave copies in flight from a freed stage buffer
    ScopeExit cleanup([&] {
        if (st) cudaStreamSynchronize(st);
        if (hc_tmp) cudaFree(hc_tmp);
        if (q3r_tmp) cudaFree(q3r_tmp);
        for (cudaEvent_t e : done)
            if (e) cudaEventDestroy(e);
        if (st) cudaStreamDestroy(st);
        for (void* p : stage)
            if (p) cudaFreeHost(p);
    });
    ck(cudaHostAlloc(&stage[0], kStage, cudaHostAllocDefault), "cudaHostAlloc");
    ck(cudaHostAlloc(&stage[1], kStage, cudaHostAllocDefault), "cudaHostAlloc");
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    ck(cudaEventCreate(&done[0]), "cudaEventCreate");
    ck(cudaEventCreate(&done[1]), "cudaEventCreate");
    ck(cudaEventRecord(done[0], st), "cudaEventRecord");
    ck(cudaEventRecord(done[1], st), "cudaEventRecord");

    std::vector<UniqueFd> fds;
    for (size_t i = 0; i < g.shards.size(); ++i) {
        fds.emplace_back(open(g.shards[i].c_str(), O_RDONLY));
        if (fds.back().get() < 0) throw std::runtime_error("open " + g.shards[i]);
    }

    // hc matrices go through a BF16 staging copy on the device, converted into their Q8P slot
    {
        size_t hb = 0;
        for (const Placement& p : plan.tensors)
            if (p.tier == Tier::VramDense && hc_q8_eligible(*p.tensor)) hb = std::max<size_t>(hb, p.tensor->bytes);
        if (hb) ck(cudaMalloc(&hc_tmp, hb), "cudaMalloc hc staging");
    }
    size_t off = 0;
    int buf = 0;
    for (const Placement& p : plan.tensors) {
        if (p.tier != Tier::VramDense) continue;
        const GgufTensor& t = *p.tensor;
        GpuTensor gt;
        if (host_resident(t)) {
            void* h = nullptr;
            ck(cudaHostAlloc(&h, t.bytes, cudaHostAllocMapped), "cudaHostAlloc host-resident tensor");
            host_bufs_.push_back(h);   // owned (and freed by the destructor) from here, a failed read included
            for (size_t r = 0; r < t.bytes;) {
                const ssize_t got = pread(fds[t.shard].get(), static_cast<char*>(h) + r, t.bytes - r, off_t(t.file_offset + r));
                if (got <= 0) throw std::runtime_error("short read of " + t.name);
                r += size_t(got);
            }
            ck(cudaHostGetDevicePointer(&gt.dev, h, 0), "host-resident tensor device pointer");
            gt.type = t.type;
            gt.dims = t.dims;
            gt.bytes = t.bytes;
            tensors_.emplace(t.name, std::move(gt));
            continue;
        }
        gt.dev = static_cast<char*>(base_) + off;
        gt.type = t.type;
        gt.dims = t.dims;
        gt.bytes = t.bytes;
        const bool to_q8 = hc_q8_eligible(t);
        char* dst = static_cast<char*>(to_q8 ? hc_tmp : gt.dev);
        // double-buffered: read chunk k into one staging buffer while chunk k-1 copies
        for (size_t done_b = 0; done_b < t.bytes;) {
            const size_t n = std::min(kStage, t.bytes - done_b);
            ck(cudaEventSynchronize(done[buf]), "cudaEventSynchronize");
            for (size_t r = 0; r < n;) {
                const ssize_t got = pread(fds[t.shard].get(), static_cast<char*>(stage[buf]) + r, n - r, off_t(t.file_offset + done_b + r));
                if (got <= 0) throw std::runtime_error("short read of " + t.name);
                r += size_t(got);
            }
            ck(cudaMemcpyAsync(dst + done_b, stage[buf], n, cudaMemcpyHostToDevice, st), "cudaMemcpyAsync");
            ck(cudaEventRecord(done[buf], st), "cudaEventRecord");
            buf ^= 1;
            done_b += n;
        }
        if (to_q8) {   // after its copies on the same stream; the next tensor's copies wait for it
            const size_t ne = size_t(t.dims[0]) * t.dims[1];
            int8_t* q = static_cast<int8_t*>(gt.dev);
            k_bf16_to_q8p<<<unsigned((ne + 255) / 256), 256, 0, st>>>(static_cast<const uint16_t*>(hc_tmp), q,
                                                                       reinterpret_cast<__half*>(q + ne), ne / 32);
            ck(cudaGetLastError(), "hc to Q8P");
            gt.type = kTypeQ8P;
            gt.bytes = q8p_bytes(t);
        }
        tensors_.emplace(t.name, std::move(gt));
        off += tensor_slot(t, q3r_on);
    }
    if (hc_tmp) {
        ck(cudaStreamSynchronize(st), "hc to Q8P");
        cudaFree(std::exchange(hc_tmp, nullptr));
    }
    // Q3_K -> Q3R in place, through one temporary (the slots were sized for the larger of the two)
    if (q3r_on) {
        size_t tmp_bytes = 0;
        for (const Placement& p : plan.tensors)
            if (p.tier == Tier::VramDense && q3r_eligible(*p.tensor))
                tmp_bytes = std::max(tmp_bytes, q3r::bytes(p.tensor->dims[1], p.tensor->dims[0]));
        if (tmp_bytes) {
            ck(cudaMalloc(&q3r_tmp, tmp_bytes), "cudaMalloc q3r temporary");
            for (const Placement& p : plan.tensors) {
                if (p.tier != Tier::VramDense || !q3r_eligible(*p.tensor)) continue;
                GpuTensor& t = tensors_.at(p.tensor->name);
                const size_t qb = q3r::bytes(t.rows(), t.cols());
                q3r::repack(t.dev, q3r_tmp, t.rows(), t.cols(), st);
                ck(cudaMemcpyAsync(t.dev, q3r_tmp, qb, cudaMemcpyDeviceToDevice, st), "q3r copy back");
                t.type = kTypeQ3R;
                t.bytes = qb;
            }
            ck(cudaStreamSynchronize(st), "q3r repack");
            cudaFree(std::exchange(q3r_tmp, nullptr));
        }
    }
    ck(cudaStreamSynchronize(st), "cudaStreamSynchronize");   // the staging resources go with `cleanup`
    split_fused();
    seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Fused tensors of newer qwen4exp GGUFs (llama.cpp's create_merged), each [part a rows | part b
// rows]; their parts are registered as row-range views under the split names the kernels look
// up. ggml rows are contiguous, so a view is an offset; a view reads past its last row into the
// next part or the slot's padding, which the kernels allow (they discard those rows).
//   blk.N.attn_qkv_gate       -> attn_qkv | attn_gate      (gate: value_dim rows = ssm_out's columns)
//   blk.N.ssm_beta_alpha      -> ssm_beta | ssm_alpha      (n_v_heads rows each)
//   blk.N.hc_{attn,ffn}_down_inject -> hc_*_down | hc_*_inject (down: hc rank rows = hc_*_up's columns)
// The split parts keep the fused tensor's type (Q8_0 for Qwen4-35B-A3B's hc), so the hc mix takes its
// generic path (the fused decode kernels read BF16 or Q8P).
void GpuWeights::split_fused() {
    struct Rule {
        const char *fused, *a, *b;
        int how;   // 0: b = cols of <prefix><ref>; 1: halves; 2: a = cols of <prefix><ref>
        const char* ref;
    };
    static const Rule rules[] = {
        {"attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", 0, "ssm_out.weight"},
        {"ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", 1, nullptr},
        {"hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", 2, "hc_attn_up.weight"},
        {"hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", 2, "hc_ffn_up.weight"},
    };
    std::vector<std::pair<std::string, GpuTensor>> add;
    for (const auto& [name, t] : tensors_) {
        for (const Rule& r : rules) {
            const std::string suf = std::string(".") + r.fused;
            if (name.size() <= suf.size() || name.compare(name.size() - suf.size(), suf.size(), suf) != 0) continue;
            const std::string prefix = name.substr(0, name.size() - suf.size() + 1);
            const uint64_t rb = ggml_type::row_bytes(t.type, t.cols());
            if (!rb || t.dims.size() != 2) throw std::runtime_error("GpuWeights: cannot split fused tensor " + name);
            int64_t rows_a;
            if (r.how == 1) {
                rows_a = t.rows() / 2;
            } else {
                const GpuTensor* ref = find(prefix + r.ref);
                if (!ref) throw std::runtime_error("GpuWeights: " + name + " without " + prefix + r.ref);
                rows_a = r.how == 0 ? t.rows() - ref->cols() : ref->cols();
            }
            const int64_t rows_b = t.rows() - rows_a;
            if (rows_a <= 0 || rows_b <= 0) throw std::runtime_error("GpuWeights: bad split of " + name);
            add.emplace_back(prefix + r.a, GpuTensor{t.dev, t.type, {t.cols(), rows_a}, size_t(rb * rows_a)});
            add.emplace_back(prefix + r.b, GpuTensor{static_cast<char*>(t.dev) + rb * rows_a, t.type, {t.cols(), rows_b}, size_t(rb * rows_b)});
        }
    }
    for (auto& [n, t] : add)
        if (!tensors_.emplace(n, std::move(t)).second) throw std::runtime_error("GpuWeights: both fused and split tensors for " + n);
}

const GpuTensor* GpuWeights::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const GpuTensor& GpuWeights::get(const std::string& name) const {
    const GpuTensor* t = find(name);
    if (!t) throw std::runtime_error("GpuWeights: no tensor " + name);
    return *t;
}

}  // namespace flashrt::qwen4exp
