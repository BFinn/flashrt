// SPDX-License-Identifier: Apache-2.0
// The numbers flashrt's files and tensors are identified by, in one place: the ggml tensor type
// ids it handles (ggml.h's enum ggml_type, MIT), flashrt's own converted types, and the magics of
// flashrt's own files.
#pragma once

#include <cstdint>

namespace flashrt {

namespace ggml_type {
constexpr uint32_t kF32 = 0;
constexpr uint32_t kF16 = 1;
constexpr uint32_t kQ4_0 = 2;
constexpr uint32_t kQ5_0 = 6;
constexpr uint32_t kQ8_0 = 8;
constexpr uint32_t kQ3_K = 11;
constexpr uint32_t kQ4_K = 12;
constexpr uint32_t kQ5_K = 13;
constexpr uint32_t kQ6_K = 14;
constexpr uint32_t kIQ4_NL = 20;
constexpr uint32_t kIQ4_XS = 23;
constexpr uint32_t kBF16 = 30;
constexpr uint32_t kQ2_0 = 42;

// Bytes and weights per block of the ggml types flashrt reads (ggml.c's type traits, MIT);
// {0, 0} for a type flashrt does not know.
struct BlockInfo {
    uint32_t bytes, elems;
};
constexpr BlockInfo block_info(uint32_t t) {
    switch (t) {
        case kF32: return {4, 1};
        case kF16: case kBF16: return {2, 1};
        case kQ4_0: return {18, 32};
        case kQ5_0: return {22, 32};
        case kQ8_0: return {34, 32};
        case kIQ4_NL: return {18, 32};
        case kQ2_0: return {18, 64};
        case kQ3_K: return {110, 256};
        case kQ4_K: return {144, 256};
        case kQ5_K: return {176, 256};
        case kQ6_K: return {210, 256};
        case kIQ4_XS: return {136, 256};
        default: return {0, 0};
    }
}
// Bytes of one row of n weights; 0 when the type is unknown or n is not a whole number of blocks.
constexpr uint64_t row_bytes(uint32_t t, int64_t n) {
    const BlockInfo b = block_info(t);
    return b.elems && n % b.elems == 0 ? uint64_t(n / b.elems) * b.bytes : 0;
}
}  // namespace ggml_type

// GpuTensor types outside ggml's ids: Q3_K converted to Q3R (kernels/cuda/q3r.h); BF16 converted
// to Q8P: int8 [rows][cols], then fp16 scales [rows][cols / 32] (Q8_0's values, planar)
constexpr uint32_t kTypeQ3R = 1000;
constexpr uint32_t kTypeQ8P = 1001;

// File magics (the first int64 of the file), ASCII little-endian
constexpr int64_t kStateMagicV1 = 0x46525354;   // "FRST": a Forward state file (fp16 KV)
constexpr int64_t kStateMagicV2 = 0x46525332;   // "FRS2": the same with the KV format
constexpr int64_t kCachePriorMagic = 0x50435246;   // "FRCP": routing counts (fr_bench --save-counts)

}  // namespace flashrt
