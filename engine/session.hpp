// SPDX-License-Identifier: Apache-2.0
// One loaded model serving one sequence at a time: the engine side of the protocol in
// docs/design.md. It owns the weights, the host expert arena and the VRAM expert cache, the
// CPU pool with its doorbell miss server, the forward pass, and the optional MTP draft head.
//
// generate() reuses the longest usable prefix of the previous sequence: the whole of it when the
// new prompt extends it, else the latest checkpoint inside the shared prefix (the recurrent state
// cannot be rewound to an arbitrary position): the one at the end of the previous prompt, on the
// GPU, or one of those taken during earlier prefills, in host RAM. Else nothing. The prompt's new
// tokens are prefilled in batches (reference path), then decoding runs on the fast path, plain
// or speculative (the MTP head drafts K tokens, the target verifies them in one window, exact
// speculative sampling).
#pragma once

#include "kernels/cuda/sample.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace flashrt {

struct SessionOptions {
    std::string model;                // first shard of the target GGUF
    std::string mtp;                  // the MTP draft GGUF ("" = no speculation)
    std::string draft_vocab;          // token ranking for the head's trimmed LM head ("" = full)
    int draft_vocab_n = 32768;
    int mtp_bits = 0;                 // the head's experts: 8, 4 or 2; 0 = 2 for a Q2_0 target (frees VRAM for cache slots; same
                                      // acceptance, sw65), 8 otherwise (Qwen4-35B-A3B: 2.02 against 1.88 tokens per round, sw135)
    int spec_k = 2;                   // drafts per round (0 = plain decoding); with spec_adapt, the most per round
    // Adaptive draft depth (sw151): each round drafts the K in 1..spec_k that maximizes the expected tokens
    // per round, 1 + sum_j P(L >= j), over the round's relative cost, 1 + spec_cost * K. P(L >= j) comes from
    // running estimates of each draft position's acceptance, kept across requests. The choice uses earlier
    // rounds only, so sampled drafting stays exact. spec_cost: one draft's cost over a round's base cost
    // (sw150, Flash-Next: 0.34-0.48 by corpus). 0 (--spec-cost auto, sw153): learned from the rounds' own
    // wall time, a line ms = a + b K fitted over the recent rounds; the cost is b / a.
    bool spec_adapt = false;
    float spec_cost = 0.38f;
    // Confident prefix (sw153): draft spec_k, then verify the leading j drafts while the product of
    // their steps' top probabilities under the head stays >= spec_stop (at least one). Argmax drafts:
    // each draft's own probability. Sampled drafts: q's largest, a property of q's shape fixed before
    // the draw, so speculative sampling stays exact. 0 = off; not with spec_adapt.
    float spec_stop = 0.0f;
    int max_ctx = 262144;
    bool kv_q8 = true;
    int kv_hot = 4096;                // q8 host KV with this many GPU blocks per layer (0 = all in VRAM)
    int workers = 8;
    int reserve_mib = 512;            // VRAM left free after the expert cache: requests vary more than fr_bench's runs (256 there; sw64, sw86)
    int swap_budget = 64;             // expert-cache uploads per step, as CachePolicyConfig (sw89: 8 -> 32, sw104: 32 -> 64)
    float cache_admit = 1.0f, cache_margin = 1.2f;   // the adaptive cache's admission, as CachePolicyConfig (sw100)
    float cache_seed_scale = 0.03f;                  // its warm-up, as CachePolicyConfig (sw104)
    // the fill after a chunked prompt: the routing of its last cache_tail_tokens tokens added at
    // cache_tail_weight times the whole prompt's (0: off; sw111)
    int cache_tail_tokens = 16;
    float cache_tail_weight = 0.0f;
    int prefill_batch = 64;
    int prefill_chunk = 0;            // prompts adding at least chunk_min tokens prefill in chunks of this
    int chunk_min = 256;              // (the experts stream to the GPU; the expert cache is rebuilt after);
    int prefill_chunk_max = 16384;    // 0: the longest that fits the free VRAM, up to prefill_chunk_max
    std::string cache_prior;          // routing counts of a calibration prefill (fr_bench --save-counts)
    // Prefix reuse beyond the end of the previous prompt: up to `ckpts` recurrent-state
    // checkpoints in pinned host RAM (113 MiB each for qwen4exp with the MTP head), taken during
    // a prefill at chunk ends at least ckpt_interval tokens apart. And once prompts have shown a
    // fixed tail after growing text (one diverged from the previous prompt within its last
    // ckpt_tail tokens), also before each prompt's last tokens, as many as that tail rounded up to
    // 8: the next prompt then reuses up to there. 0 turns the tail checkpoint off.
    int ckpts = 8;
    int ckpt_interval = 4096;
    int ckpt_tail = 64;
    bool cache_check = false;         // log the expert cache's consistency after each request (diagnostics)
};

struct GenerateRequest {
    std::vector<int32_t> prompt;
    int max_new = 256;
    sample::Params sampling;
    uint64_t seed = 0;
    std::vector<int32_t> stop_ids;
    // Phase-aware sampling: once the token switch_id is generated (the server passes </think> when
    // the prompt opens reasoning), the tokens after it are sampled with `after`. -1: off.
    int32_t switch_id = -1;
    sample::Params after;
    // Teacher forcing (bench/spec_replay.py, sw149): the i-th generated token is force[i] instead
    // of the engine's pick while i < force.size(), and drafts are the head's argmax, kept while
    // they equal it, as fr_bench --teacher does. Every arm of a comparison then decodes the same
    // tokens, whatever the numerics (cache content, prefill chunks) would have picked.
    std::vector<int32_t> force;
    // tests only (engine_smoke.py --faults, FLASHRT_TEST_HOOKS=1):
    int fail_at = 0;                  // throw after the first prefill step (1) or in the first decode step (2)
    bool first_top = false;           // report the first generated position's top logits
};

struct GenerateResult {
    int generated = 0, prompt_tokens = 0, reused = 0;
    double prompt_ms = 0, decode_ms = 0;
    std::string finish;               // "stop", "length", "cancelled"
    long drafts_proposed = 0, drafts_accepted = 0;
    std::vector<long> drafts_kept;    // speculative: rounds by the drafts they kept (0 .. K; empty without MTP)
    std::vector<long> drafts_depth;   // adaptive depth: rounds by the drafts they proposed (0 .. K; empty otherwise)
    float drafts_cost = 0.0f;         // adaptive depth: the draft cost in use at the end (learned with spec_cost 0)
    // FLASHRT_ROUND_LOG=1: one entry per round, [drafted, verified, kept, start ms (from the decode's
    // start), draft ms, verify ms, each draft's top probability under the head...]
    std::vector<std::vector<float>> rounds;
    long cache_hits = 0, cache_misses = 0;   // routed experts in the decode: in the VRAM cache, or not
    double miss_ms = 0;               // the host's time computing those misses
    int cache_slots = 0;              // the expert cache's slots after the request
    std::vector<std::pair<int32_t, float>> first_top;   // with GenerateRequest::first_top: (id, logit), best first
};

class Session {
public:
    explicit Session(const SessionOptions& o);   // loads everything; throws on failure
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    int max_context() const;
    int n_vocab() const;
    std::string arch() const;
    bool speculative() const;
    // False after a failure the process cannot recover from: a doorbell timeout (the miss server
    // is out of step with the GPU) or a sticky CUDA error. The engine should exit.
    bool healthy() const;
    // The memory guard's kill switch tripped (sw138): the engine should exit with code 75, which
    // the server passes on so systemd does not restart into the same memory pressure.
    bool memory_stopped() const;

    // on_token gets every generated token (the stop token is not reported); on_progress gets
    // (prompt tokens done, total) during the prefill. `cancel` is polled between steps.
    // An invalid request throws before anything changes, so the next request still reuses the
    // previous sequence. A failure during the request resets the session to an empty sequence
    // (the next request starts cold) and rethrows; if even that is impossible, healthy() turns
    // false.
    GenerateResult generate(const GenerateRequest& r, const std::function<void(int32_t)>& on_token,
                            const std::function<void(int, int)>& on_progress, const std::atomic<bool>& cancel);

private:
    GenerateResult run(const GenerateRequest& r, const std::function<void(int32_t)>& on_token,
                       const std::function<void(int, int)>& on_progress, const std::atomic<bool>& cancel);
    struct Impl;
    std::unique_ptr<Impl> m_;
};

}  // namespace flashrt
