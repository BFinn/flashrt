// SPDX-License-Identifier: Apache-2.0
// Programmatic dependent launch (sw139). A kernel launched with launch_pdl may start while the
// kernel before it finishes: before pdl_wait() it may read only data no kernel of the step writes
// (weights), since with early triggers even the kernel two back may still be running; L2
// prefetches of anything are safe (L2 is coherent). pdl_trigger() lets the next dependent start.
// Both are no-ops below sm_90 or without the launch attribute. FLASHRT_PDL=0 launches plainly.
#pragma once

#include "kernels/cuda/pdl.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace flashrt {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
// [p, p + bytes) into L2, one 128-byte line per step over nthreads threads (this one is tid)
__device__ __forceinline__ void pdl_prefetch_l2(const void* p, size_t bytes, int tid, int nthreads) {
    const char* b = static_cast<const char*>(p);
    for (size_t off = size_t(tid) * 128; off < bytes; off += size_t(nthreads) * 128)
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(b + off));
}


template <typename... P, typename... A>
inline void launch_pdl(unsigned family, void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, A&&... args) {
    if (!pdl_enabled(family)) {
        kernel<<<grid, block, smem, st>>>(std::forward<A>(args)...);
        return;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, std::forward<A>(args)...);
    if (e != cudaSuccess) throw std::runtime_error(std::string("launch_pdl: ") + cudaGetErrorString(e));
}

}  // namespace flashrt
