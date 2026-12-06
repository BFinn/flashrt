# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.24)
project(flashrt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(FLASHRT_CUDA   "Build the CUDA parts" ON)
# -march=native: the binaries then run only on CPUs like the build machine's. Every result in
# bench/results was built with it ON. Without it the CPU miss path's float code is not contracted
# to FMA, so its arithmetic can differ in the last bits. (The AVX-512 expert kernel has its own
# flags and a runtime check either way.)
option(FLASHRT_NATIVE "Tune CPU code for the build machine (-march=native)" OFF)

if(FLASHRT_NATIVE)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=native>)
endif()
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)

find_package(Threads REQUIRED)
enable_testing()

# ---- core: platform services shared by the engine and the tools
add_library(flashrt_core STATIC
  core/platform.cpp
  core/gguf.cpp
  core/expert_arena.cpp
  core/row_reader.cpp
  core/mem_guard.cpp
  core/cpu_pool.cpp
  core/json.cpp)
target_include_directories(flashrt_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(flashrt_core PUBLIC Threads::Threads)

# ---- quant packs
add_library(flashrt_q2_0 STATIC
  quant/q2_0/q2_0.cpp
  quant/q2_0/q2_0_avx512.cpp
  quant/q2_0/moe_cpu.cpp)
target_link_libraries(flashrt_q2_0 PUBLIC flashrt_core)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties(quant/q2_0/q2_0_avx512.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-mf16c;-mfma")
endif()

# ---- architectures
add_library(flashrt_qwen4exp STATIC
  arch/qwen4exp/spec.cpp
  arch/qwen4exp/experts.cpp
  arch/qwen4exp/ple.cpp)
target_link_libraries(flashrt_qwen4exp PUBLIC flashrt_core flashrt_q2_0)


# ---- phase 0 probes
add_executable(membw tools/membw.cpp)
target_link_libraries(membw PRIVATE flashrt_core)
add_executable(ssdrand tools/ssdrand.cpp)
target_link_libraries(ssdrand PRIVATE Threads::Threads)
add_executable(bench_q2_0 tools/bench_q2_0.cpp)
target_link_libraries(bench_q2_0 PRIVATE flashrt_q2_0)
add_executable(fr_load tools/fr_load.cpp)
target_link_libraries(fr_load PRIVATE flashrt_qwen4exp)
add_executable(fr_ple tools/fr_ple.cpp)
target_link_libraries(fr_ple PRIVATE flashrt_qwen4exp)
add_executable(fr_inspect tools/fr_inspect.cpp)
target_link_libraries(fr_inspect PRIVATE flashrt_qwen4exp flashrt_q2_0)
add_executable(bench_moe_cpu tools/bench_moe_cpu.cpp)
target_link_libraries(bench_moe_cpu PRIVATE flashrt_q2_0)
add_executable(gguf_dump tools/gguf_dump.cpp)
target_link_libraries(gguf_dump PRIVATE flashrt_core)

# route_trace links a llama.cpp build (source tree with build/ inside):
#   -DFLASHRT_LLAMA_DIR=$LLAMA_CPP
set(FLASHRT_LLAMA_DIR "" CACHE PATH "llama.cpp source tree with a build/ directory, for route_trace")
if(FLASHRT_LLAMA_DIR)
  find_library(LLAMA_LIB llama HINTS ${FLASHRT_LLAMA_DIR}/build/bin ${FLASHRT_LLAMA_DIR}/build/src REQUIRED NO_DEFAULT_PATH)
  find_library(GGML_LIB ggml HINTS ${FLASHRT_LLAMA_DIR}/build/bin ${FLASHRT_LLAMA_DIR}/build/ggml/src REQUIRED NO_DEFAULT_PATH)
  find_library(GGML_BASE_LIB ggml-base HINTS ${FLASHRT_LLAMA_DIR}/build/bin ${FLASHRT_LLAMA_DIR}/build/ggml/src REQUIRED NO_DEFAULT_PATH)
  add_executable(route_trace tools/route_trace.cpp)
  target_include_directories(route_trace PRIVATE ${FLASHRT_LLAMA_DIR}/include ${FLASHRT_LLAMA_DIR}/ggml/include)
  target_link_libraries(route_trace PRIVATE ${LLAMA_LIB} ${GGML_LIB} ${GGML_BASE_LIB})
  get_filename_component(LLAMA_LIB_DIR ${LLAMA_LIB} DIRECTORY)
  set_target_properties(route_trace PROPERTIES BUILD_RPATH ${LLAMA_LIB_DIR})
  add_executable(ref_dump tools/ref_dump.cpp)
  target_include_directories(ref_dump PRIVATE ${FLASHRT_LLAMA_DIR}/include ${FLASHRT_LLAMA_DIR}/ggml/include)
  target_link_libraries(ref_dump PRIVATE ${LLAMA_LIB} ${GGML_LIB} ${GGML_BASE_LIB})
  set_target_properties(ref_dump PROPERTIES BUILD_RPATH ${LLAMA_LIB_DIR})
endif()

if(FLASHRT_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120)
  endif()
  # The kernels use int8 mma.sync m16n8k32, cp.async and ldmatrix (sm_80) and programmatic
  # dependent launch (sm_90). They are tuned and measured on sm_120 only.
  foreach(arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-(real|virtual)$" "" a "${arch}")
    if(a MATCHES "^[0-9]+[af]?$")
      string(REGEX REPLACE "[af]$" "" a "${a}")
      if(a LESS 90)
        message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}: flashrt needs sm_90 or newer "
                            "(it is built and measured for 120)")
      endif()
    else()
      message(WARNING "CMAKE_CUDA_ARCHITECTURES=${arch} cannot be checked: flashrt needs sm_90 or newer "
                      "(it is built and measured for 120)")
    endif()
  endforeach()
  set(CMAKE_CUDA_STANDARD 20)
  add_executable(h2dbw tools/h2dbw.cu)
  target_link_libraries(h2dbw PRIVATE flashrt_core CUDA::cudart)

  # dense mat-vec over ggml's vendored CUDA kernels (MIT, third_party/ggml)
  add_library(flashrt_gemv STATIC kernels/cuda/ggml_gemv.cu kernels/cuda/ggml_shim.cu kernels/cuda/q3r.cu
    # prefill: matrix-matrix products (ggml's MMQ, one file per weight type; cuBLAS for BF16)
    kernels/cuda/ggml_gemm.cu kernels/cuda/moe_q2.cu
    # decode: routed experts kept in ggml block layout (non-Q2_0 expert types)
    kernels/cuda/moe_ggml.cu kernels/cuda/mmvq_q8_0.cu
    kernels/cuda/mmq_q2_0.cu kernels/cuda/mmq_q4_0.cu kernels/cuda/mmq_q5_0.cu kernels/cuda/mmq_q8_0.cu
    kernels/cuda/mmq_q3_k.cu kernels/cuda/mmq_q4_k.cu kernels/cuda/mmq_q5_k.cu kernels/cuda/mmq_q6_k.cu
    kernels/cuda/mmq_iq4_xs.cu kernels/cuda/mmq_iq4_nl.cu)
  target_include_directories(flashrt_gemv PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/src/ggml-cuda)
  target_include_directories(flashrt_gemv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  # --use_fast_math covers this whole library: ggml's kernels, which upstream builds with it, and
  # flashrt's own kernels here (moe_q2.cu, q3r.cu); their KLD results were measured with it. The
  # arch/ kernels build without it. Moving a kernel across that line changes its outputs (KLD gate).
  # diag_suppress 177: ggml's headers define static helpers that most files here do not use.
  target_compile_options(flashrt_gemv PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --extended-lambda --expt-relaxed-constexpr -Xcudafe=--diag_suppress=177>)
  target_link_libraries(flashrt_gemv PUBLIC CUDA::cudart CUDA::cublas)

  if(FLASHRT_LLAMA_DIR)
    add_executable(test_gemv tests/test_gemv.cpp)
    target_include_directories(test_gemv PRIVATE ${FLASHRT_LLAMA_DIR}/ggml/include)
    target_link_libraries(test_gemv PRIVATE flashrt_gemv ${GGML_BASE_LIB} ${GGML_LIB})
    set_target_properties(test_gemv PROPERTIES BUILD_RPATH ${LLAMA_LIB_DIR})
    add_test(NAME gemv COMMAND test_gemv)
  endif()
  # stubs for binaries that do not link libggml (never next to libggml: see the file)
  add_library(flashrt_ggml_stubs STATIC kernels/cuda/ggml_stubs.cpp)
  target_include_directories(flashrt_ggml_stubs PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/include)
  add_library(flashrt_qwen4exp_gpu STATIC arch/qwen4exp/gpu_weights.cu arch/qwen4exp/blocks.cu arch/qwen4exp/hc.cu
    arch/qwen4exp/gdn.cu arch/qwen4exp/qsa.cu arch/qwen4exp/moe_ref.cu arch/qwen4exp/ple.cu arch/qwen4exp/forward.cu
    arch/qwen4exp/moe_fast.cu arch/qwen4exp/moe_stream.cu arch/qwen4exp/mtp.cu kernels/cuda/sample.cu)
  target_link_libraries(flashrt_qwen4exp_gpu PUBLIC flashrt_qwen4exp flashrt_gemv)
  add_executable(fr_gpu_load tools/fr_gpu_load.cpp)
  target_link_libraries(fr_gpu_load PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)   # stubs last

  # the engine process: the JSON-lines protocol over a Session
  add_executable(flashrt-engine engine/main.cpp engine/session.cpp)
  target_link_libraries(flashrt-engine PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)   # stubs last

  add_executable(fr_bench tools/fr_bench.cpp)
  target_link_libraries(fr_bench PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)   # stubs last
  add_executable(fr_kld tools/fr_kld.cpp)
  target_link_libraries(fr_kld PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)   # stubs last
  add_executable(fr_parity tools/fr_parity.cpp)
  target_link_libraries(fr_parity PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)   # stubs last

  add_executable(bench_mma tools/bench_mma.cu)
  add_executable(bench_pdl tools/bench_pdl.cu)
  add_executable(bench_mmq tools/bench_mmq.cpp)
  target_link_libraries(bench_mmq PRIVATE flashrt_gemv flashrt_ggml_stubs)
  add_executable(bench_gemv tools/bench_gemv.cpp)
  target_link_libraries(bench_gemv PRIVATE flashrt_gemv flashrt_ggml_stubs)
  add_executable(test_moe_hits tests/test_moe_hits.cpp)
  target_link_libraries(test_moe_hits PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)   # stubs last
  add_test(NAME moe_hits COMMAND test_moe_hits)
  add_executable(test_moe_ggml tests/test_moe_ggml.cpp)
  target_link_libraries(test_moe_ggml PRIVATE flashrt_gemv flashrt_ggml_stubs)   # stubs last
  add_test(NAME moe_ggml COMMAND test_moe_ggml)
  add_executable(test_moe_q tests/test_moe_q.cpp)
  target_link_libraries(test_moe_q PRIVATE flashrt_gemv flashrt_ggml_stubs)
  add_test(NAME moe_q COMMAND test_moe_q)
  add_executable(test_gemm tests/test_gemm.cpp)
  target_link_libraries(test_gemm PRIVATE flashrt_gemv flashrt_core flashrt_ggml_stubs)
  add_test(NAME gemm COMMAND test_gemm)
  set_tests_properties(gemm PROPERTIES SKIP_RETURN_CODE 77)   # needs FLASHRT_TEST_MODEL
  add_executable(test_gdn tests/test_gdn.cpp)
  target_link_libraries(test_gdn PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)   # stubs last
  add_test(NAME gdn COMMAND test_gdn)
  add_executable(test_gdn_decode tests/test_gdn_decode.cpp)
  target_link_libraries(test_gdn_decode PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)   # stubs last
  add_test(NAME gdn_decode COMMAND test_gdn_decode)
  add_executable(test_linear_multi tests/test_linear_multi.cpp)
  target_link_libraries(test_linear_multi PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)
  add_test(NAME linear_multi COMMAND test_linear_multi)
  add_executable(test_hc_decode tests/test_hc_decode.cpp)
  target_link_libraries(test_hc_decode PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)
  add_test(NAME hc_decode COMMAND test_hc_decode)
  add_executable(test_route_topk tests/test_route_topk.cpp)
  target_link_libraries(test_route_topk PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)
  add_test(NAME route_topk COMMAND test_route_topk)
  add_executable(test_idx_select tests/test_idx_select.cpp)
  target_link_libraries(test_idx_select PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)
  add_test(NAME idx_select COMMAND test_idx_select)
  add_executable(test_argmax tests/test_argmax.cpp)
  target_link_libraries(test_argmax PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)
  add_test(NAME argmax COMMAND test_argmax)
  add_executable(test_moe_q2 tests/test_moe_q2.cpp)
  target_link_libraries(test_moe_q2 PRIVATE flashrt_gemv flashrt_q2_0 flashrt_core flashrt_ggml_stubs)
  add_test(NAME moe_q2 COMMAND test_moe_q2)
  set_tests_properties(moe_q2 PROPERTIES SKIP_RETURN_CODE 77)   # needs FLASHRT_TEST_MODEL
  add_executable(test_mtp_convert tests/test_mtp_convert.cu)
  target_link_libraries(test_mtp_convert PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)   # stubs last
  add_test(NAME mtp_convert COMMAND test_mtp_convert)
  add_executable(test_sample tests/test_sample.cpp)
  target_link_libraries(test_sample PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)   # stubs last
  add_test(NAME sample COMMAND test_sample)
  add_executable(test_spec_sample tests/test_spec_sample.cpp)
  target_link_libraries(test_spec_sample PRIVATE flashrt_qwen4exp_gpu flashrt_gemv flashrt_ggml_stubs)
  add_test(NAME spec_sample COMMAND test_spec_sample)
  # these need the GPU; CI compiles them and runs `ctest -L cpu`
  set_tests_properties(moe_hits moe_q gemm gdn gdn_decode linear_multi hc_decode route_topk idx_select argmax moe_q2 mtp_convert sample spec_sample PROPERTIES LABELS gpu)
  if(FLASHRT_LLAMA_DIR)
    set_tests_properties(gemv PROPERTIES LABELS gpu)
  endif()
endif()

# ---- tests
add_executable(test_cpu_pool tests/test_cpu_pool.cpp)
target_link_libraries(test_cpu_pool PRIVATE flashrt_core)
add_test(NAME cpu_pool COMMAND test_cpu_pool)
add_executable(test_q2_0 tests/test_q2_0.cpp)
target_link_libraries(test_q2_0 PRIVATE flashrt_q2_0)
add_test(NAME q2_0 COMMAND test_q2_0)
add_executable(test_moe_cpu tests/test_moe_cpu.cpp)
target_link_libraries(test_moe_cpu PRIVATE flashrt_q2_0)
add_test(NAME moe_cpu COMMAND test_moe_cpu)
add_executable(test_json tests/test_json.cpp)
target_link_libraries(test_json PRIVATE flashrt_core)
add_test(NAME json COMMAND test_json)
add_executable(test_gguf tests/test_gguf.cpp)
target_link_libraries(test_gguf PRIVATE flashrt_core)
add_test(NAME gguf COMMAND test_gguf)
add_executable(test_row_reader tests/test_row_reader.cpp)
target_link_libraries(test_row_reader PRIVATE flashrt_core)
add_test(NAME row_reader COMMAND test_row_reader)
add_executable(test_mem_guard tests/test_mem_guard.cpp)
target_link_libraries(test_mem_guard PRIVATE flashrt_core)
add_test(NAME mem_guard COMMAND test_mem_guard)
set_tests_properties(cpu_pool q2_0 moe_cpu json gguf row_reader mem_guard PROPERTIES LABELS cpu)
