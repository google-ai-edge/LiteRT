# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

load("@rules_cc//cc:cc_import.bzl", "cc_import")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//third_party/nvidia_cuda:build_defs.bzl", "cuda_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//litert:__subpackages__"],
)

# Headers that experimental/megakernel's cuda_library takes by label.
exports_files(
    [
        "decode_attention.h",
        "int4_block_gemv.h",
    ],
    visibility = ["//litert/vendors/nvidia/experimental/megakernel:__pkg__"],
)

# Shared factor-size limit of the fused rotated-linear prologue kernels, zero
# CUDA dependency so pure-host compiler matchers and references share it.
cc_library(
    name = "rotated_linear_prologue_limits",
    hdrs = ["rotated_linear_prologue_limits.h"],
)

# How the dense INT4 GEMM (subbyte_gemm.cu) lays blockwise scales over the
# input dims of a weight row: host arithmetic that the kernel and its launch
# share, zero CUDA dependency.
cc_library(
    name = "subbyte_gemm_scale_blocks",
    hdrs = ["subbyte_gemm_scale_blocks.h"],
)

# Host references of the dense INT4 GEMM with scale blocks and zero points,
# zero CUDA dependency.
cc_library(
    name = "subbyte_gemm_reference",
    testonly = 1,
    hdrs = ["subbyte_gemm_reference.h"],
    deps = [
        ":subbyte_gemm_scale_blocks",
    ],
)

# Pure-host shape predicate and workspace arithmetic for the SM80+ tensor-core
# depth-128 decode attention kernel, zero CUDA dependency.
cc_library(
    name = "decode_attention_tc128_policy",
    hdrs = ["decode_attention_tc128_policy.h"],
)

cc_test(
    name = "decode_attention_tc128_policy_test",
    srcs = ["decode_attention_tc128_policy_test.cc"],
    deps = [
        ":decode_attention_tc128_policy",
        "@com_google_googletest//:gtest_main",
    ],
)

# The order in which a prefill attention launch starts its blocks of query
# rows: host arithmetic the kernels and their launches share, zero CUDA
# dependency.
cc_library(
    name = "lpt_block_order",
    hdrs = ["lpt_block_order.h"],
)

cc_test(
    name = "lpt_block_order_test",
    srcs = ["lpt_block_order_test.cc"],
    deps = [
        ":lpt_block_order",
        "@com_google_googletest//:gtest_main",
    ],
)

cuda_library(
    name = "gemma4_head_kernels_cuda",
    srcs = [
        "bias_attention.cu",
        "concat_last_axis.cu",
        "decode_attention.cu",
        "decode_attention_tc128.cu",
        "gated_delta.cu",
        "gated_delta_block.cu",
        "gated_delta_net.cu",
        "global_attention.cu",
        "hc_inject_norm.cu",
        "head_kernels.cu",
        "hyper_connection.cu",
        "int2_gemv.cu",
        "int4_block_gemv.cu",
        "int4_block_gemv_wide.cu",
        "moe_hidden_rotation.cu",
        "moe_int8.cu",
        "ple_tail.cu",
        "qkv_norm_rope.cu",
        "quant_cache.cu",
        "quant_gemm.cu",
        "quant_linear.cu",
        "rotated_linear_prologue.cu",
        "subbyte_gemm.cu",
        "subbyte_gemm_int8.cu",
        "subbyte_gemm_w8.cu",
        "tiled_attention.cu",
    ],
    hdrs = [
        "concat_last_axis.h",
        "decode_attention.h",
        "decode_attention_tc128.h",
        "gated_delta.h",
        "gated_delta_block.h",
        "gated_delta_net.h",
        "global_attention.h",
        "hc_inject_norm.cuh",
        "hc_inject_norm.h",
        "head_kernels.h",
        "hyper_connection.h",
        "int2_gemv.h",
        "int4_block_gemv.cuh",
        "int4_block_gemv.h",
        "moe_hidden_rotation.h",
        "moe_int8.h",
        "ple_tail.h",
        "qkv_norm_rope.h",
        "quant_cache.h",
        "quant_gemm.h",
        "quant_linear.h",
        "rotated_linear_prologue.h",
        "rotated_linear_rotation.cuh",
        "rotated_linear_rotation_tile.inc",
        "subbyte_gemm.h",
        "tiled_attention.h",
    ],
    # Tensor-core instructions require SM80; also include RTX Blackwell kernels.
    # copybara:uncomment_begin(google-only)
    # copts = [
    # "--no-cuda-gpu-arch=sm_60",
    # "--no-cuda-gpu-arch=sm_70",
    # "--cuda-gpu-arch=sm_120",
    # ],
    # copybara:uncomment_end
    linkstatic = 1,
    tags = ["manual"],
    deps = [
        ":decode_attention_tc128_policy",
        ":lpt_block_order",
        ":rotated_linear_prologue_limits",
        ":subbyte_gemm_scale_blocks",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_import(
    name = "gemma4_head_kernels_archive",
    static_library = ":gemma4_head_kernels_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "gemma4_head_kernels",
    hdrs = [
        "concat_last_axis.h",
        "decode_attention.h",
        "decode_attention_tc128.h",
        "gated_delta.h",
        "gated_delta_block.h",
        "gated_delta_net.h",
        "global_attention.h",
        "hc_inject_norm.h",
        "head_kernels.h",
        "hyper_connection.h",
        "int2_gemv.h",
        "int4_block_gemv.h",
        "moe_hidden_rotation.h",
        "moe_int8.h",
        "ple_tail.h",
        "qkv_norm_rope.h",
        "quant_cache.h",
        "quant_gemm.h",
        "quant_linear.h",
        "rotated_linear_prologue.h",
        "subbyte_gemm.h",
        "tiled_attention.h",
    ],
    tags = ["manual"],
    deps = [
        ":decode_attention_tc128_policy",
        ":gemma4_head_kernels_archive",
        ":rotated_linear_prologue_limits",
        "@local_cuda//:cuda_headers",
    ],
)

# Products over LUT-coded weights (TFLite blockwise quantization V3: NVIDIA
# Model Optimizer NVFP4 and FP8), dense and mixture-of-experts.
cuda_library(
    name = "lut_kernels_cuda",
    srcs = [
        "lut_linear.cu",
        "lut_moe.cu",
    ],
    hdrs = [
        "lut_linear.cuh",
        "lut_linear.h",
        "lut_moe.h",
    ],
    # copybara:uncomment_begin(google-only)
    # copts = [
    # "--no-cuda-gpu-arch=sm_60",
    # "--no-cuda-gpu-arch=sm_70",
    # "--cuda-gpu-arch=sm_120",
    # ],
    # copybara:uncomment_end
    linkstatic = 1,
    tags = ["manual"],
    deps = [
        "@local_cuda//:cuda_runtime",
    ],
)

cc_import(
    name = "lut_kernels_archive",
    static_library = ":lut_kernels_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "lut_kernels",
    hdrs = [
        "lut_linear.h",
        "lut_moe.h",
    ],
    tags = ["manual"],
    deps = [
        ":lut_kernels_archive",
        "@local_cuda//:cuda_headers",
    ],
)

cc_test(
    name = "lut_kernels_test",
    srcs = ["lut_kernels_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":lut_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# Host references of the quant_linear kernels, for tests.
cc_library(
    name = "quant_linear_reference",
    testonly = 1,
    hdrs = ["quant_linear_reference.h"],
    tags = ["manual"],
    deps = [":gemma4_head_kernels"],
)

cc_test(
    name = "quant_linear_test",
    srcs = ["quant_linear_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":quant_linear_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "quant_gemm_test",
    srcs = ["quant_gemm_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":quant_linear_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "qkv_norm_rope_test",
    srcs = ["qkv_norm_rope_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "int4_block_gemv_test",
    srcs = ["int4_block_gemv_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# Host references of the Gated DeltaNet kernels, for tests.
cc_library(
    name = "gated_delta_reference",
    testonly = 1,
    hdrs = ["gated_delta_reference.h"],
    tags = ["manual"],
    deps = [":gemma4_head_kernels"],
)

# The references against the decompositions in closed form: needs no GPU.
cc_test(
    name = "gated_delta_reference_test",
    srcs = ["gated_delta_reference_test.cc"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:linux_aarch64": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gated_delta_reference",
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "gated_delta_test",
    srcs = ["gated_delta_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:linux_aarch64": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gated_delta_reference",
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "gated_delta_net_test",
    srcs = ["gated_delta_net_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:linux_aarch64": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "gated_delta_block_test",
    srcs = ["gated_delta_block_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:linux_aarch64": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gated_delta_reference",
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# What the gated delta block and the short convolution decide on the host:
# needs no GPU.
cc_test(
    name = "gated_delta_block_params_test",
    srcs = ["gated_delta_block_params_test.cc"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:linux_aarch64": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# Host model of the hyper-connection inject and norm kernel, zero CUDA
# dependency.
cc_library(
    name = "hc_inject_norm_reference",
    testonly = 1,
    hdrs = ["hc_inject_norm_reference.h"],
)

cc_test(
    name = "hc_inject_norm_test",
    srcs = ["hc_inject_norm_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:linux_aarch64": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":hc_inject_norm_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "hyper_connection_test",
    srcs = ["hyper_connection_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:linux_aarch64": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "ple_tail_test",
    srcs = ["ple_tail_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:linux_aarch64": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "int2_gemv_test",
    srcs = ["int2_gemv_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "gemma4_head_kernels_test",
    srcs = ["gemma4_head_kernels_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "//litert/vendors/nvidia:bytecode",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "decode_attention_benchmark_test",
    srcs = ["decode_attention_benchmark_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "decode_attention_test",
    srcs = ["decode_attention_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "decode_attention_tc128_test",
    srcs = ["decode_attention_tc128_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "global_attention_test",
    srcs = ["global_attention_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_library(
    name = "quant_attention_reference",
    testonly = True,
    hdrs = ["quant_attention_reference.h"],
    tags = ["manual"],
)

cc_test(
    name = "quant_attention_test",
    srcs = ["quant_attention_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":quant_attention_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "tiled_attention_test",
    srcs = ["tiled_attention_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "quant_linear_benchmark_test",
    srcs = ["quant_linear_benchmark_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "subbyte_gemm_benchmark_test",
    srcs = ["subbyte_gemm_benchmark_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "subbyte_gemm_int8_test",
    srcs = ["subbyte_gemm_int8_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "subbyte_gemm_scale_blocks_test",
    srcs = ["subbyte_gemm_scale_blocks_test.cc"],
    deps = [
        ":subbyte_gemm_reference",
        ":subbyte_gemm_scale_blocks",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "subbyte_gemm_test",
    srcs = ["subbyte_gemm_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":subbyte_gemm_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# How the QSA indexer's selection shares a row's keys among its threads: host
# arithmetic the kernels and their launches share.
cc_library(
    name = "qsa_select_plan",
    hdrs = ["qsa_select_plan.h"],
)

cc_test(
    name = "qsa_select_plan_test",
    srcs = ["qsa_select_plan_test.cc"],
    deps = [
        ":qsa_select_plan",
        "@com_google_googletest//:gtest_main",
    ],
)

# Qwen 4's sparse attention (QSA): the indexer and the sparse attention of
# odml.qsa_indexer_update and odml.sparse_sdpa_transposed. Their own archive,
# so the kernels above do not rebuild with them.
cuda_library(
    name = "qsa_kernels_cuda",
    srcs = [
        "general_attention.cu",
        "qsa_indexer.cu",
        "qsa_sparse_attention.cu",
    ],
    hdrs = [
        "general_attention.h",
        "qsa_common.cuh",
        "qsa_indexer.h",
        "qsa_sparse_attention.h",
    ],
    # copybara:uncomment_begin(google-only)
    # copts = [
    # "--no-cuda-gpu-arch=sm_60",
    # "--no-cuda-gpu-arch=sm_70",
    # "--cuda-gpu-arch=sm_120",
    # ],
    # copybara:uncomment_end
    linkstatic = 1,
    tags = ["manual"],
    deps = [
        ":lpt_block_order",
        ":qsa_select_plan",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_import(
    name = "qsa_kernels_archive",
    static_library = ":qsa_kernels_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "qsa_kernels",
    hdrs = [
        "general_attention.h",
        "qsa_indexer.h",
        "qsa_sparse_attention.h",
    ],
    tags = ["manual"],
    deps = [
        ":qsa_kernels_archive",
        "@local_cuda//:cuda_headers",
    ],
)

# Host references of the QSA kernels, for tests.
cc_library(
    name = "qsa_reference",
    testonly = 1,
    hdrs = [
        "general_attention_reference.h",
        "qsa_reference.h",
    ],
    tags = ["manual"],
)

cc_test(
    name = "qsa_kernels_test",
    srcs = ["qsa_kernels_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":qsa_kernels",
        ":qsa_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# What the sparse attention launch decides on the host: needs no GPU.
cc_test(
    name = "qsa_attention_params_test",
    srcs = ["qsa_attention_params_test.cc"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":qsa_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "qsa_benchmark_test",
    srcs = ["qsa_benchmark_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":qsa_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "general_attention_test",
    srcs = ["general_attention_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":qsa_kernels",
        ":qsa_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# The decode step's kernels over several sequence slots in one launch (a
# batched decode step), each slot's results those of its own launch. Their own
# archive and their own copy of the device code (decode_attention_blocks.cuh):
# the kernels above are not rebuilt or changed.
cuda_library(
    name = "slot_kernels_cuda",
    srcs = [
        "cache_write_slots.cu",
        "decode_attention_slots.cu",
        "qkv_norm_rope_slots.cu",
    ],
    hdrs = [
        "block_sync.cuh",
        "cache_write_slots.h",
        "decode_attention.h",
        "decode_attention_blocks.cuh",
        "decode_attention_slots.h",
        "qkv_norm_rope.h",
        "qkv_norm_rope_slots.h",
    ],
    # copybara:uncomment_begin(google-only)
    # copts = [
    # "--no-cuda-gpu-arch=sm_60",
    # "--no-cuda-gpu-arch=sm_70",
    # "--cuda-gpu-arch=sm_120",
    # ],
    # copybara:uncomment_end
    linkstatic = 1,
    tags = ["manual"],
    deps = [
        "@local_cuda//:cuda_runtime",
    ],
)

cc_import(
    name = "slot_kernels_archive",
    static_library = ":slot_kernels_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "slot_kernels",
    hdrs = [
        "cache_write_slots.h",
        "decode_attention_slots.h",
        "qkv_norm_rope_slots.h",
    ],
    tags = ["manual"],
    deps = [
        ":gemma4_head_kernels",
        ":slot_kernels_archive",
        "@local_cuda//:cuda_headers",
    ],
)

cc_test(
    name = "decode_attention_slots_test",
    srcs = ["decode_attention_slots_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":slot_kernels",
        ":slot_test_util",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_library(
    name = "slot_test_util",
    testonly = 1,
    hdrs = ["slot_test_util.h"],
    tags = ["manual"],
    deps = [
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "qkv_norm_rope_slots_test",
    srcs = ["qkv_norm_rope_slots_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":slot_kernels",
        ":slot_test_util",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "cache_write_slots_test",
    srcs = ["cache_write_slots_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":slot_kernels",
        ":slot_test_util",
        "//litert/vendors/nvidia/compiler:int8_cache_write_kernel",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "moe_slot_rows_test",
    srcs = ["moe_slot_rows_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":slot_test_util",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# Host references for MoE subbyte weight re-encoding, Kronecker hidden
# rotation, and brute-force MoE evaluation (no CUDA dependency).
cc_library(
    name = "moe_ext_reference",
    testonly = 1,
    hdrs = ["moe_ext_reference.h"],
)

cc_test(
    name = "moe_ext_reference_test",
    srcs = ["moe_ext_reference_test.cc"],
    deps = [
        ":moe_ext_reference",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "moe_hidden_rotation_test",
    srcs = ["moe_hidden_rotation_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":moe_ext_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# The kernels of INT2 mixture-of-experts weights against the INT4 kernels
# over the same weights widened.
cc_test(
    name = "moe_int2_test",
    srcs = ["moe_int2_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":moe_ext_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# Host reference of the rotated_linear prologue kernel, zero CUDA dependency.
cc_library(
    name = "rotated_linear_prologue_reference",
    testonly = 1,
    hdrs = ["rotated_linear_prologue_reference.h"],
    deps = [
        ":rotated_linear_prologue_limits",
    ],
)

cc_test(
    name = "rotated_linear_prologue_reference_test",
    srcs = ["rotated_linear_prologue_reference_test.cc"],
    deps = [
        ":rotated_linear_prologue_reference",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "rotated_linear_prologue_test",
    srcs = ["rotated_linear_prologue_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":rotated_linear_prologue_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# The tiled rotation into the quantizing group GEMV, held to its results not
# depending on how a step is laid out on the device.
cc_test(
    name = "rotated_linear_group_parity_test",
    srcs = ["rotated_linear_group_parity_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":rotated_linear_prologue_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "concat_last_axis_test",
    srcs = ["concat_last_axis_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# Host reference of the INT8 MoE kernels (moe_int8.h), zero CUDA dependency.
cc_library(
    name = "moe_int8_reference",
    testonly = 1,
    hdrs = ["moe_int8_reference.h"],
)

cc_test(
    name = "moe_int8_reference_test",
    srcs = ["moe_int8_reference_test.cc"],
    deps = [
        ":moe_int8_reference",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "moe_int8_test",
    srcs = ["moe_int8_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":moe_int8_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# The prefill products of odml.rotated_linear groups on the int8 tensor cores
# (rotated_linear_gemm.h). Calls the prologue of :gemma4_head_kernels.
cuda_library(
    name = "rotated_linear_gemm_cuda",
    srcs = ["rotated_linear_gemm.cu"],
    hdrs = [
        "rotated_linear_gemm.h",
        "rotated_linear_prologue.h",
    ],
    # copybara:uncomment_begin(google-only)
    # # The architectures of :gemma4_head_kernels_cuda.
    # copts = [
    # "--no-cuda-gpu-arch=sm_60",
    # "--no-cuda-gpu-arch=sm_70",
    # "--cuda-gpu-arch=sm_120",
    # ],
    # copybara:uncomment_end
    linkstatic = 1,
    tags = ["manual"],
    deps = [
        ":rotated_linear_prologue_limits",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_import(
    name = "rotated_linear_gemm_archive",
    static_library = ":rotated_linear_gemm_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "rotated_linear_gemm",
    hdrs = ["rotated_linear_gemm.h"],
    tags = ["manual"],
    deps = [
        ":gemma4_head_kernels",
        ":rotated_linear_gemm_archive",
        "@local_cuda//:cuda_headers",
    ],
)

# Host arithmetic of the prefill group: the weights' code sums its launch
# takes, and the product of a row (no CUDA).
cc_library(
    name = "rotated_linear_gemm_reference",
    hdrs = ["rotated_linear_gemm_reference.h"],
    tags = ["manual"],
)

cc_test(
    name = "rotated_linear_gemm_test",
    srcs = ["rotated_linear_gemm_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        ":rotated_linear_gemm",
        ":rotated_linear_gemm_reference",
        ":rotated_linear_prologue_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "rotated_linear_gemm_tile_test",
    srcs = ["rotated_linear_gemm_tile_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":rotated_linear_gemm",
        ":rotated_linear_gemm_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "prefill_bounded_attention_test",
    srcs = ["prefill_bounded_attention_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gemma4_head_kernels",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia/compiler:grouped_prefill_attention",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)
