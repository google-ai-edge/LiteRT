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
        ":moe_stream_mailbox",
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
        ":lut_linear_formats",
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
        ":lut_linear_formats",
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

# Mapped-pinned mailbox and device-memory shadow protocol shared by host
# sessions and CUDA streaming MoE kernels (no CUDA dependency).
cc_library(
    name = "moe_stream_mailbox",
    hdrs = ["moe_stream_mailbox.h"],
)

# Names of the debug switches of the streaming MoE and the clock of its traces
# (header-only, no dependency).
cc_library(
    name = "moe_stream_instrumentation",
    hdrs = ["moe_stream_instrumentation.h"],
)

cc_test(
    name = "moe_stream_protocol_test",
    srcs = ["moe_stream_protocol_test.cc"],
    deps = [
        ":moe_stream_mailbox",
        "@com_google_googletest//:gtest_main",
    ],
)

# Sliding-window lookahead MoE CUDA kernels (router-select and streaming MoE).
cuda_library(
    name = "windowed_moe_cuda",
    srcs = ["windowed_moe.cu"],
    hdrs = ["windowed_moe.h"],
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
        ":moe_stream_mailbox",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_import(
    name = "windowed_moe_archive",
    static_library = ":windowed_moe_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "windowed_moe",
    hdrs = ["windowed_moe.h"],
    tags = ["manual"],
    deps = [
        ":moe_stream_mailbox",
        ":windowed_moe_archive",
        "@local_cuda//:cuda_headers",
    ],
)

cc_test(
    name = "windowed_moe_test",
    srcs = ["windowed_moe_test.cc"],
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
        ":moe_stream_instrumentation",
        ":moe_stream_mailbox",
        ":windowed_moe",
        "//litert/cc:litert_expected",
        "//litert/vendors/nvidia/dispatch:moe_stream_session_cuda",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:fake_expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:io_executor",
        "//third_party/odml/litert/weight_loader/streaming:packed_expert_codec",
        "//third_party/odml/litert/weight_loader/streaming:synthetic_expert_bank",
        "//third_party/odml/litert/weight_loader/streaming:windowed_moe_reference",
        "//third_party/odml/litert/weight_loader/streaming:windowed_op_schema",
        "//third_party/odml/litert/weight_loader/streaming:windowed_router",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# BEGIN SMOE LANE 2
cc_library(
    name = "moe_cache_layout",
    hdrs = ["moe_cache_layout.h"],
)

cc_library(
    name = "moe_cache_class_lru",
    hdrs = ["moe_cache_class_lru.h"],
    deps = [":moe_cache_layout"],
)

cc_test(
    name = "moe_cache_class_lru_host_test",
    srcs = ["moe_cache_class_lru_host_test.cc"],
    deps = [
        ":moe_cache_class_lru",
        ":moe_cache_layout",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "lut_linear_formats",
    hdrs = ["lut_linear_formats.h"],
)

cc_test(
    name = "lut_linear_formats_test",
    srcs = ["lut_linear_formats_test.cc"],
    deps = [
        ":lut_linear_formats",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "lut_linear_test",
    srcs = ["lut_linear_test.cc"],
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
        ":lut_linear_formats",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_library(
    name = "lut_moe_reference",
    testonly = 1,
    hdrs = ["lut_moe_reference.h"],
    deps = [":lut_linear_formats"],
)

cc_test(
    name = "lut_moe_host_test",
    srcs = ["lut_moe_host_test.cc"],
    deps = [
        ":lut_linear_formats",
        ":lut_moe_reference",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "lut_moe_test",
    srcs = ["lut_moe_test.cc"],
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
        ":lut_linear_formats",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cuda_library(
    name = "moe_cache_kernels_cuda",
    srcs = ["moe_cache_kernels.cu"],
    hdrs = ["moe_cache_kernels.h"],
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
        ":lut_kernels",
        ":moe_cache_class_lru",
        ":moe_cache_layout",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_import(
    name = "moe_cache_kernels_archive",
    static_library = ":moe_cache_kernels_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "moe_cache_kernels",
    hdrs = ["moe_cache_kernels.h"],
    tags = ["manual"],
    deps = [
        ":lut_kernels",
        ":moe_cache_kernels_archive",
        ":moe_cache_layout",
        "@local_cuda//:cuda_headers",
    ],
)

cc_library(
    name = "moe_cache_test_service",
    testonly = 1,
    hdrs = ["moe_cache_test_service.h"],
    tags = ["manual"],
    deps = [
        ":moe_cache_layout",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_library(
    name = "moe_cache_gpu_test_util",
    testonly = 1,
    hdrs = ["moe_cache_gpu_test_util.h"],
    tags = ["manual"],
    deps = [
        ":moe_cache_class_lru",
        ":moe_cache_kernels",
        ":moe_cache_layout",
        ":moe_cache_test_service",
        "@com_google_googletest//:gtest",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "moe_cache_gpu_test",
    srcs = ["moe_cache_gpu_test.cc"],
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
        ":moe_cache_class_lru",
        ":moe_cache_gpu_test_util",
        ":moe_cache_kernels",
        ":moe_cache_layout",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# Keep first-use publication in a separate process, even when the other cache
# tests are sharded or shuffled.
cc_test(
    name = "moe_cache_preload_gpu_test",
    srcs = ["moe_cache_preload_gpu_test.cc"],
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
        ":moe_cache_gpu_test_util",
        "@com_google_googletest//:gtest_main",
    ],
)
# END SMOE LANE 2

# BEGIN impl-1
# The kernels of odml.gdp3_block, odml.wide_residual_read and
# odml.wide_residual_write: what they decide on the host is inline in their
# headers, so host tests and plugin headers need no CUDA archive.
cc_library(
    name = "gdp3_wide_residual_headers",
    hdrs = [
        "gdp3_block.h",
        "wide_residual.h",
    ],
    deps = [
        "@local_cuda//:cuda_headers",
    ],
)

# Their own archive, so the kernels above do not rebuild with them.
cuda_library(
    name = "gdp3_wide_residual_kernels_cuda",
    srcs = [
        "gdp3_block.cu",
        "wide_residual.cu",
    ],
    hdrs = [
        "gdp3_block.h",
        "wide_residual.h",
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
    name = "gdp3_wide_residual_kernels_archive",
    static_library = ":gdp3_wide_residual_kernels_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "gdp3_wide_residual_kernels",
    hdrs = [
        "gdp3_block.h",
        "wide_residual.h",
    ],
    tags = ["manual"],
    deps = [
        ":gdp3_wide_residual_kernels_archive",
        "@local_cuda//:cuda_headers",
    ],
)

# Host reference of odml.gdp3_block, zero dependency.
cc_library(
    name = "gdp3_reference",
    testonly = 1,
    hdrs = ["gdp3_reference.h"],
)

# What odml.gdp3_block decides on the host and its reference against closed
# forms: needs no GPU.
cc_test(
    name = "gdp3_block_host_test",
    srcs = ["gdp3_block_host_test.cc"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:linux_aarch64": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gdp3_reference",
        ":gdp3_wide_residual_headers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "gdp3_block_test",
    srcs = ["gdp3_block_test.cc"],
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
        ":gdp3_reference",
        ":gdp3_wide_residual_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# Host references of the wide residual read and write, zero dependency.
cc_library(
    name = "wide_residual_reference",
    testonly = 1,
    hdrs = ["wide_residual_reference.h"],
)

# odml.clamped_relu_square as native TensorRT layers: header only.
cc_library(
    name = "clamped_relu_square",
    hdrs = ["clamped_relu_square.h"],
    deps = [
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

# What the wide residual kernels decide on the host, their references against
# closed forms and the layers of odml.clamped_relu_square against its
# definition: needs no GPU.
cc_test(
    name = "wide_residual_host_test",
    srcs = ["wide_residual_host_test.cc"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:linux_aarch64": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":clamped_relu_square",
        ":gdp3_wide_residual_headers",
        ":wide_residual_reference",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "wide_residual_test",
    srcs = ["wide_residual_test.cc"],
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
        ":gdp3_wide_residual_kernels",
        ":wide_residual_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)
# END impl-1

# BEGIN impl-2
cc_library(
    name = "dsa_headers",
    hdrs = ["dsa_attention.h"],
    tags = ["manual"],
    deps = ["@local_cuda//:cuda_headers"],
)

cuda_library(
    name = "dsa_kernels_cuda",
    srcs = ["dsa_attention.cu"],
    hdrs = [
        "dsa_attention.h",
        "qsa_common.cuh",
        "qsa_indexer.h",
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
    deps = ["@local_cuda//:cuda_runtime"],
)

cc_import(
    name = "dsa_kernels_archive",
    static_library = ":dsa_kernels_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "dsa_kernels",
    hdrs = ["dsa_attention.h"],
    tags = ["manual"],
    deps = [
        ":dsa_kernels_archive",
        "@local_cuda//:cuda_headers",
    ],
)

cc_library(
    name = "dsa_reference",
    testonly = 1,
    hdrs = ["dsa_reference.h"],
)

cc_test(
    name = "dsa_attention_host_test",
    srcs = ["dsa_attention_host_test.cc"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:linux_aarch64": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":dsa_headers",
        ":dsa_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
    ],
)

cc_test(
    name = "dsa_attention_test",
    srcs = ["dsa_attention_test.cc"],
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
        ":dsa_kernels",
        ":dsa_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)
# END impl-2

cc_library(
    name = "mamba2_block_params",
    hdrs = ["mamba2_block_params.h"],
)

cc_library(
    name = "mamba2_reference",
    testonly = True,
    hdrs = ["mamba2_reference.h"],
    deps = [":mamba2_block_params"],
)

cc_test(
    name = "mamba2_block_host_test",
    srcs = ["mamba2_reference_test.cc"],
    deps = [
        ":mamba2_block_params",
        ":mamba2_reference",
        "@com_google_googletest//:gtest_main",
    ],
)

cuda_library(
    name = "mamba2_block_cuda",
    srcs = ["mamba2_block.cu"],
    hdrs = ["mamba2_block.h"],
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
        ":mamba2_block_params",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_import(
    name = "mamba2_block_archive",
    static_library = ":mamba2_block_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "mamba2_block",
    hdrs = ["mamba2_block.h"],
    tags = ["manual"],
    deps = [
        ":mamba2_block_archive",
        ":mamba2_block_params",
        "@local_cuda//:cuda_headers",
    ],
)

cc_test(
    name = "mamba2_block_test",
    srcs = ["mamba2_block_test.cc"],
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
        ":mamba2_block",
        ":mamba2_block_params",
        ":mamba2_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)
