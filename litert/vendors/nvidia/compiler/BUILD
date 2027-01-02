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
load("//litert/build_common:litert_build_defs.bzl", "if_google", "litert_dynamic_lib")
load("//third_party/nvidia_cuda:build_defs.bzl", "cuda_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//litert:__subpackages__"],
)

cuda_library(
    name = "cache_update_kernel_cuda",
    srcs = ["cache_update_kernel.cu"],
    hdrs = ["cache_update_kernel.h"],
    # copybara:uncomment linkstatic = 1,
    tags = ["manual"],
    deps = ["@local_cuda//:cuda_runtime"],
)

cc_import(
    name = "cache_update_kernel_archive",
    static_library = ":cache_update_kernel_cuda",
    tags = ["manual"],
)

cc_library(
    name = "cache_update_kernel",
    hdrs = ["cache_update_kernel.h"],
    tags = ["manual"],
    deps = [
        ":cache_update_kernel_archive",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cuda_library(
    name = "int8_cache_write_kernel_cuda",
    srcs = ["int8_cache_write_kernel.cu"],
    hdrs = ["int8_cache_write_kernel.h"],
    # copybara:uncomment linkstatic = 1,
    tags = ["manual"],
    deps = ["@local_cuda//:cuda_runtime"],
)

cc_import(
    name = "int8_cache_write_kernel_archive",
    static_library = ":int8_cache_write_kernel_cuda",
    tags = ["manual"],
)

cc_library(
    name = "int8_cache_write_kernel",
    hdrs = ["int8_cache_write_kernel.h"],
    tags = ["manual"],
    deps = [
        ":int8_cache_write_kernel_archive",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_library(
    name = "int8_cache_write_plugin",
    srcs = ["int8_cache_write_plugin.cc"],
    hdrs = ["int8_cache_write_plugin.h"],
    tags = ["manual"],
    deps = [
        ":int8_cache_write_kernel",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "int8_cache_write_plugin_test",
    srcs = ["int8_cache_write_plugin_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    deps = [
        ":int8_cache_write_plugin",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "int8_cache_write_kernel_gpu_test",
    srcs = ["int8_cache_write_kernel_gpu_test.cc"],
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
        ":int8_cache_write_kernel",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_library(
    name = "cache_update_plugin",
    srcs = ["cache_update_plugin.cc"],
    hdrs = ["cache_update_plugin.h"],
    tags = ["manual"],
    deps = [
        ":cache_update_kernel",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "cache_update_plugin_test",
    srcs = ["cache_update_plugin_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    deps = [
        ":cache_update_plugin",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "cache_update_plugin_gpu_test",
    srcs = ["cache_update_plugin_gpu_test.cc"],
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
        ":cache_update_kernel",
        ":cache_update_plugin",
        ":subbyte_gemv_plugin",  # TensorRT-RTX addPluginV3 compatibility header.
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_library(
    name = "subbyte_gemv_plugin",
    srcs = ["subbyte_gemv_plugin.cc"],
    hdrs = [
        "subbyte_gemv_plugin.h",
        "tensorrt_rtx_plugin_compat.h",
    ],
    tags = ["manual"],
    deps = [
        ":concat_last_axis_plugin",
        ":rotated_linear_prologue_plugin",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "rotated_linear_prologue_plugin",
    srcs = ["rotated_linear_prologue_plugin.cc"],
    hdrs = ["rotated_linear_prologue_plugin.h"],
    tags = ["manual"],
    deps = [
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "//litert/vendors/nvidia/trtllm:rotated_linear_prologue_limits",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "rotated_linear_gemm_group_plugin",
    srcs = ["rotated_linear_gemm_group_plugin.cc"],
    hdrs = ["rotated_linear_gemm_group_plugin.h"],
    tags = ["manual"],
    deps = [
        ":subbyte_gemv_plugin",
        "//litert/vendors/nvidia/trtllm:rotated_linear_gemm",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "concat_last_axis_plugin",
    srcs = ["concat_last_axis_plugin.cc"],
    hdrs = ["concat_last_axis_plugin.h"],
    tags = ["manual"],
    deps = [
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "qkv_norm_rope_plugin",
    srcs = ["qkv_norm_rope_plugin.cc"],
    hdrs = ["qkv_norm_rope_plugin.h"],
    tags = ["manual"],
    deps = [
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "quant_linear_plugin",
    srcs = ["quant_linear_plugin.cc"],
    hdrs = ["quant_linear_plugin.h"],
    tags = ["manual"],
    deps = [
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "gated_delta_plugin",
    srcs = ["gated_delta_plugin.cc"],
    hdrs = ["gated_delta_plugin.h"],
    tags = ["manual"],
    deps = [
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "hyper_connection_plugin",
    srcs = ["hyper_connection_plugin.cc"],
    hdrs = ["hyper_connection_plugin.h"],
    tags = ["manual"],
    deps = [
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

# Pure host matcher for multi-stream residual injection and grouped RMS norm
# subgraphs lowered to LiteRtNvidiaHcInjectNorm, without TensorRT or CUDA.
cc_library(
    name = "hc_inject_norm_match",
    hdrs = ["hc_inject_norm_match.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc:litert_element_type",
        "//litert/cc/internal:litert_tfl_types",
        "//litert/compiler/cc:litert_model",
        "//litert/compiler/cc:litert_op_options",
        "@flatbuffers",
    ],
)

cc_test(
    name = "hc_inject_norm_match_test",
    srcs = ["hc_inject_norm_match_test.cc"],
    deps = [
        ":hc_inject_norm_match",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

# Pure host matcher for shared-KV attention head subgraphs lowered to
# LiteRtNvidiaQkvNormRope with shared_kv = 1, without TensorRT or CUDA.
cc_library(
    name = "shared_kv_heads_match",
    hdrs = ["shared_kv_heads_match.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc:litert_element_type",
        "//litert/compiler/cc:litert_model",
        "//litert/compiler/cc:litert_op_options",
        "@flatbuffers",
    ],
)

cc_test(
    name = "shared_kv_heads_match_test",
    srcs = ["shared_kv_heads_match_test.cc"],
    deps = [
        ":shared_kv_heads_match",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

# Pure host matcher for per-channel INT8 SwiGLU subgraphs fused into
# LiteRtNvidiaSubbyteGemv, without TensorRT or CUDA.
cc_library(
    name = "int8_swiglu_match",
    hdrs = ["int8_swiglu_match.h"],
    deps = [
        ":hc_inject_norm_match",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc/internal:litert_tfl_types",
        "//litert/compiler/cc:litert_model",
        "//litert/compiler/cc:litert_op_options",
    ],
)

cc_test(
    name = "int8_swiglu_match_test",
    srcs = ["int8_swiglu_match_test.cc"],
    deps = [
        ":int8_swiglu_match",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

[
    cc_test(
        name = "hc_inject_norm_graph" + suffix + "_test",
        srcs = ["hc_inject_norm_graph_test.cc"],
        env = env,
        local_defines = defines,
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
            ":hyper_connection_plugin",
            ":tensorrt_graph_builder",
            "//litert/c:litert_model_types",
            "//litert/c:litert_op_code",
            "//litert/c/internal:litert_compiler_context",
            "//litert/cc:litert_buffer_ref",
            "//litert/compiler/cc:litert_model",
            "//litert/core/model",
            "//litert/vendors/nvidia:tensorrt_logger",
            "//litert/vendors/nvidia/trtllm:hc_inject_norm_reference",
            "//tflite/schema:schema_fbs",
            "@com_google_googletest//:gtest_main",
            "@flatbuffers",
            "@local_cuda//:cuda_headers",
            "@local_cuda//:cuda_runtime",
            "@local_tensorrt_rtx//:tensorrt_rtx_headers",
            "@local_tensorrt_rtx//:tensorrt_rtx_stub",
        ],
    )
    for suffix, env, defines in [
        (
            "",
            {
                "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
                "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
            },
            [],
        ),
        (
            "_off",
            {
                "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
                "LITERT_NVIDIA_TENSORRT_FUSE_HC_INJECT_NORM": "0",
                "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
            },
            ["HC_INJECT_NORM_SWITCH_OFF=1"],
        ),
    ]
]

cc_library(
    name = "ple_tail_plugin",
    srcs = ["ple_tail_plugin.cc"],
    hdrs = ["ple_tail_plugin.h"],
    tags = ["manual"],
    deps = [
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "lut_linear_plugin",
    srcs = ["lut_linear_plugin.cc"],
    hdrs = ["lut_linear_plugin.h"],
    tags = ["manual"],
    deps = [
        ":lut_moe_plugin_fields",
        "//litert/vendors/nvidia/trtllm:lut_kernels",
        "//litert/vendors/nvidia/trtllm:lut_linear_formats",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "lut_moe_plugin",
    srcs = ["lut_moe_plugin.cc"],
    hdrs = ["lut_moe_plugin.h"],
    tags = ["manual"],
    deps = [
        ":lut_moe_plugin_fields",
        "//litert/vendors/nvidia/trtllm:lut_kernels",
        "//litert/vendors/nvidia/trtllm:lut_linear_formats",
        "//litert/vendors/nvidia/trtllm:moe_cache_kernels",
        "//litert/vendors/nvidia/trtllm:moe_cache_layout",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

# The blockwise INT4 weights of a fully connected op that the CUDA GEMV and
# GEMM take, and the constants derived from them. Free of TensorRT.
cc_library(
    name = "blockwise_fc_weights",
    hdrs = ["blockwise_fc_weights.h"],
    deps = [
        ":diffusion_lowering",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "blockwise_fc_weights_test",
    srcs = ["blockwise_fc_weights_test.cc"],
    deps = [
        ":blockwise_fc_weights",
        ":diffusion_lowering",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "moe_scale_blocks",
    hdrs = ["moe_scale_blocks.h"],
)

cc_test(
    name = "moe_scale_blocks_test",
    srcs = ["moe_scale_blocks_test.cc"],
    deps = [
        ":moe_scale_blocks",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "moe_placement",
    hdrs = ["moe_placement.h"],
)

cc_test(
    name = "moe_placement_test",
    srcs = ["moe_placement_test.cc"],
    deps = [
        ":moe_placement",
        "@com_google_googletest//:gtest_main",
    ],
)

# Pure C++ MoE weight encoding IDs and INT2->INT4 re-encoding tables (shared by
# moe_ext_op and moe_plugin without pulling FlatBuffers into dispatch_api_so).
cc_library(
    name = "moe_ext_encoding",
    hdrs = ["moe_ext_encoding.h"],
)

# The forms of the "moe" custom op beyond blockwise INT4 experts: what the
# plugin decides about them without TensorRT.
cc_library(
    name = "moe_ext_op",
    hdrs = ["moe_ext_op.h"],
    deps = [
        ":moe_ext_encoding",
        ":moe_scale_blocks",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_element_type",
        "//litert/compiler/cc:litert_model",
        "@flatbuffers",
    ],
)

cc_test(
    name = "moe_ext_op_test",
    srcs = ["moe_ext_op_test.cc"],
    deps = [
        ":moe_ext_op",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

cc_test(
    name = "moe_ext_plugin_test",
    srcs = ["moe_ext_plugin_test.cc"],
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
        ":moe_ext_encoding",
        ":moe_plugin",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "//litert/vendors/nvidia/trtllm:moe_ext_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "moe_ext_plugin_gathered_prefill_test",
    srcs = ["moe_ext_plugin_test.cc"],
    env = {
        "LITERT_NVIDIA_MOE_PREFILL_UNIQUE_ROWS": "0",
    },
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
        ":moe_ext_encoding",
        ":moe_plugin",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "//litert/vendors/nvidia/trtllm:moe_ext_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "moe_ext_graph_test",
    srcs = ["moe_ext_graph_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":moe_ext_encoding",
        ":moe_plugin",
        ":tensorrt_graph_builder",
        ":weight_store_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/trtllm:moe_ext_reference",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "moe_ext_graph_switches_off_test",
    srcs = ["moe_ext_graph_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_MOE_CINT2": "0",
        "LITERT_NVIDIA_TENSORRT_MOE_HIDDEN_ROTATION": "0",
        "LITERT_NVIDIA_TENSORRT_MOE_INT8": "0",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
    local_defines = ["MOE_EXT_SWITCHES_OFF=1"],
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
        ":moe_ext_encoding",
        ":moe_plugin",
        ":tensorrt_graph_builder",
        ":weight_store_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/trtllm:moe_ext_reference",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# Pure host matcher and factor dequantizer for top-level Kronecker rotation
# chains (RESHAPE -> FC [-> TRANSPOSE -> FC -> TRANSPOSE] -> RESHAPE), without
# TensorRT or CUDA dependencies so its tests run on CPU.
cc_library(
    name = "moe_input_rotation",
    hdrs = ["moe_input_rotation.h"],
    deps = [
        ":moe_ext_encoding",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc:litert_element_type",
        "//litert/cc/internal:litert_tfl_types",
        "//litert/compiler/cc:litert_model",
        "//litert/vendors/nvidia/trtllm:rotated_linear_prologue_limits",
    ],
)

cc_test(
    name = "moe_input_rotation_test",
    srcs = ["moe_input_rotation_test.cc"],
    deps = [
        ":moe_input_rotation",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia/trtllm:moe_ext_reference",
        "//litert/vendors/nvidia/trtllm:rotated_linear_prologue_limits",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "kronecker_rotation_plugin",
    srcs = ["kronecker_rotation_plugin.cc"],
    hdrs = ["kronecker_rotation_plugin.h"],
    tags = ["manual"],
    deps = [
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "kronecker_rotation_plugin_test",
    srcs = ["kronecker_rotation_plugin_test.cc"],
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
        ":kronecker_rotation_plugin",
        ":moe_plugin",
        "//litert/vendors/nvidia/trtllm:moe_ext_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "moe_ext_graph_capture_test",
    srcs = ["moe_ext_graph_capture_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":moe_plugin",
        ":tensorrt_graph_builder",
        ":weight_store_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/trtllm:moe_ext_reference",
        "//litert/vendors/nvidia/trtllm:rotated_linear_prologue_limits",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# Pure host predicates recognizing odml.rotated_linear projections (single or
# last-axis CONCATENATION) feeding fused gated-delta blocks, without TensorRT.
cc_library(
    name = "gated_delta_rotated_join",
    hdrs = ["gated_delta_rotated_join.h"],
    deps = [
        ":rotated_linear_op",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc:litert_element_type",
        "//litert/cc/internal:litert_tfl_types",
        "//litert/compiler/cc:litert_model",
    ],
)

cc_test(
    name = "gated_delta_rotated_join_test",
    srcs = ["gated_delta_rotated_join_test.cc"],
    deps = [
        ":gated_delta_rotated_join",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "gated_delta_rotated_fusion_test",
    srcs = ["gated_delta_rotated_fusion_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":decomposition_source",
        ":tensorrt_graph_builder",
        ":weight_store_builder",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/core/model:model_load",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/tools:tflite_builder",
        "//litert/vendors/nvidia/trtllm:rotated_linear_gemm",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# The ops of the position preamble of a graph with QSA composites that the
# default partition policy takes into the engine: predicates over the graph,
# without TensorRT.
# Compute-density checks for small-partition filtering (BATCH_MATMUL, CONV_2D,
# FULLY_CONNECTED multiply-add thresholds), without TensorRT.
cc_library(
    name = "partition_filter",
    hdrs = ["partition_filter.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/compiler/cc:litert_model",
    ],
)

cc_test(
    name = "partition_filter_test",
    srcs = ["partition_filter_test.cc"],
    deps = [
        ":partition_filter",
        ":quant_attention_test_graph",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

# The ABS ops of hat weights (linear interpolation between the entries of a
# table) that the default partition policy takes into the engine: a predicate
# over the graph, without TensorRT.
cc_library(
    name = "hat_weights",
    hdrs = ["hat_weights.h"],
    deps = [
        "//litert/c:litert_op_code",
        "//litert/cc:litert_element_type",
        "//litert/compiler/cc:litert_model",
    ],
)

cc_test(
    name = "hat_weights_test",
    srcs = ["hat_weights_test.cc"],
    deps = [
        ":hat_weights",
        ":quant_attention_test_graph",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

# The patch embedding of a vision transformer (a CONV_2D over non-overlapping
# patches of a graph input) that the default partition policy takes into the
# engine: a predicate over the graph, without TensorRT.
cc_library(
    name = "patch_embedding",
    hdrs = ["patch_embedding.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc:litert_element_type",
        "//litert/cc/internal:litert_tfl_types",
        "//litert/compiler/cc:litert_model",
    ],
)

cc_test(
    name = "patch_embedding_test",
    srcs = ["patch_embedding_test.cc"],
    deps = [
        ":patch_embedding",
        ":quant_attention_test_graph",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "qsa_position_preamble",
    hdrs = ["qsa_position_preamble.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_element_type",
        "//litert/compiler/cc:litert_model",
    ],
)

cc_test(
    name = "qsa_position_preamble_test",
    srcs = ["qsa_position_preamble_test.cc"],
    deps = [
        ":qsa_position_preamble",
        ":quant_attention_test_graph",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

cc_library(
    name = "vision_pooling_ops",
    hdrs = ["vision_pooling_ops.h"],
    deps = [
        ":qsa_position_preamble",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_element_type",
        "//litert/compiler/cc:litert_model",
    ],
)

cc_test(
    name = "vision_pooling_ops_test",
    srcs = ["vision_pooling_ops_test.cc"],
    deps = [
        ":quant_attention_test_graph",
        ":vision_pooling_ops",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "argmax_plugin",
    srcs = ["argmax_plugin.cc"],
    hdrs = ["argmax_plugin.h"],
    tags = ["manual"],
    deps = [
        "//litert/vendors/nvidia/dispatch:greedy_sampler_kernel",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "argmax_head_graph_test",
    srcs = ["argmax_head_graph_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":argmax_plugin",
        ":quant_attention_test_graph",
        ":tensorrt_graph_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# Pure host predicates recognizing ARG_MAX over a vocabulary head, without
# TensorRT.
cc_library(
    name = "argmax_head",
    hdrs = ["argmax_head.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_element_type",
        "//litert/compiler/cc:litert_model",
    ],
)

cc_test(
    name = "argmax_head_test",
    srcs = ["argmax_head_test.cc"],
    deps = [
        ":argmax_head",
        ":quant_attention_test_graph",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "@com_google_googletest//:gtest_main",
    ],
)

# Pure host predicates over the readers of a linear-attention state, without
# TensorRT.
cc_library(
    name = "state_readers",
    hdrs = ["state_readers.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc:litert_element_type",
        "//litert/cc/internal:litert_tfl_types",
        "//litert/compiler/cc:litert_model",
    ],
)

cc_test(
    name = "state_readers_test",
    srcs = ["state_readers_test.cc"],
    deps = [
        ":quant_attention_test_graph",
        ":state_readers",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

# odml.fused_sdpa_cache_update over float ring caches kept in place: the form
# the plugin takes and its ring parameters, without TensorRT.
cc_library(
    name = "float_fused_attention",
    hdrs = ["float_fused_attention.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc:litert_element_type",
        "//litert/compiler/cc:litert_model",
        "//litert/compiler/cc:litert_op_options",
        "@flatbuffers",
    ],
)

cc_test(
    name = "float_fused_attention_test",
    srcs = ["float_fused_attention_test.cc"],
    deps = [
        ":float_fused_attention",
        ":quant_attention_test_graph",
        "//litert/c:litert_model_types",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

# The two CUDA kernels that form runs on, chained as the graph builder chains
# them, against the composite's host reference: needs a GPU, not TensorRT.
cc_test(
    name = "float_fused_attention_kernel_gpu_test",
    srcs = ["float_fused_attention_kernel_gpu_test.cc"],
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
        ":cache_update_kernel",
        ":float_fused_attention",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "//litert/vendors/nvidia/trtllm:qsa_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# A KV cache the graph only reads, extended by rows of the graph's own before
# odml.sdpa_transposed reads it: the form the plugin takes, without TensorRT.
cc_library(
    name = "cache_extension",
    hdrs = ["cache_extension.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc:litert_element_type",
        "//litert/cc/internal:litert_tfl_types",
        "//litert/compiler/cc:litert_model",
    ],
)

cc_test(
    name = "cache_extension_test",
    srcs = ["cache_extension_test.cc"],
    deps = [
        ":cache_extension",
        ":quant_attention_test_graph",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

# Dense odml.sdpa_transposed with a float query over INT8 per-tensor KV caches:
# pure host predicates over the graph and kernel shapes, without TensorRT.
cc_library(
    name = "int8_cache_sdpa",
    hdrs = ["int8_cache_sdpa.h"],
    deps = [
        ":cache_extension",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc:litert_element_type",
        "//litert/compiler/cc:litert_model",
        "//litert/compiler/cc:litert_op_options",
        "@flatbuffers",
    ],
)

cc_test(
    name = "int8_cache_sdpa_test",
    srcs = ["int8_cache_sdpa_test.cc"],
    deps = [
        ":cache_extension",
        ":int8_cache_sdpa",
        ":quant_attention_test_graph",
        "//litert/c:litert_model_types",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

# Pure-host contract for carved (odml.factorized_mlp) and exported
# (odml.blocked_ffw, odml.block_ffw) factorized-MLP composites, without
# TensorRT or CUDA.
cc_library(
    name = "factorized_mlp_form",
    hdrs = ["factorized_mlp_form.h"],
    deps = [
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
    ],
)

cc_test(
    name = "factorized_mlp_form_test",
    srcs = ["factorized_mlp_form_test.cc"],
    deps = [
        ":factorized_mlp_form",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

# Pure-host island-split check for matched op groups (such as plain-op
# factorized MLPs) whose products have no standalone lowering, without TensorRT
# or CUDA.
cc_library(
    name = "product_groups",
    hdrs = ["product_groups.h"],
    deps = [
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "product_groups_test",
    srcs = ["product_groups_test.cc"],
    deps = [
        ":product_groups",
        "@com_google_googletest//:gtest_main",
    ],
)

# Plans rewriting batched-LHS group BATCH_MATMULs as a single 3-D batched
# product without broadcasting group weights, without TensorRT.
cc_library(
    name = "grouped_batch_matmul",
    hdrs = ["grouped_batch_matmul.h"],
    deps = [
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "grouped_batch_matmul_test",
    srcs = ["grouped_batch_matmul_test.cc"],
    deps = [
        ":grouped_batch_matmul",
        "@com_google_googletest//:gtest_main",
    ],
)

# Shape checks for the unnamed-output fallback of FindFp32LogitsHead, without
# TensorRT.
cc_library(
    name = "logits_rows",
    hdrs = ["logits_rows.h"],
    deps = [
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "logits_rows_test",
    srcs = ["logits_rows_test.cc"],
    deps = [
        ":logits_rows",
        "@com_google_googletest//:gtest_main",
    ],
)

# A vocabulary head with float weights above the cap on the float weights of
# one FULLY_CONNECTED op: the form the plugin lowers over row ranges of its
# weights and the ranges, without TensorRT.
cc_library(
    name = "float_head_chunks",
    hdrs = ["float_head_chunks.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc:litert_element_type",
        "//litert/cc/internal:litert_tfl_types",
        "//litert/compiler/cc:litert_model",
    ],
)

cc_test(
    name = "float_head_chunks_test",
    srcs = ["float_head_chunks_test.cc"],
    deps = [
        ":float_head_chunks",
        ":quant_attention_test_graph",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "gated_delta_row_states",
    hdrs = ["gated_delta_row_states.h"],
    deps = [
        ":state_readers",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc:litert_element_type",
        "//litert/cc/internal:litert_tfl_types",
        "//litert/compiler/cc:litert_model",
    ],
)

cc_test(
    name = "gated_delta_row_states_test",
    srcs = ["gated_delta_row_states_test.cc"],
    deps = [
        ":gated_delta_row_states",
        ":quant_attention_test_graph",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

cc_library(
    name = "moe_plugin",
    srcs = ["moe_plugin.cc"],
    hdrs = ["moe_plugin.h"],
    tags = ["manual"],
    deps = [
        ":kronecker_rotation_plugin",
        ":moe_ext_encoding",
        ":moe_placement",
        ":moe_scale_blocks",
        "//litert/vendors/nvidia:upload_buffer",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "moe_plugin_test",
    srcs = ["moe_plugin_test.cc"],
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
        ":moe_plugin",
        "//litert/vendors/nvidia:upload_buffer",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/dispatch:moe_stream_session_cuda",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
        "//weight_loader/streaming:expert_record_layout",
        "//weight_loader/streaming:expert_record_source",
        "//weight_loader/streaming:fake_expert_record_source",
        "//weight_loader/streaming:io_executor",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# Serialization, validation, and backward-compatibility tests for MoePlugin:
# needs no GPU or TensorRT-RTX shared library.
cc_test(
    name = "moe_plugin_serialization_test",
    srcs = ["moe_plugin_serialization_test.cc"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":moe_plugin",
        ":windowed_moe_op",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "//tflite/schema:schema_fbs",
        "//weight_loader/streaming:stream_packing",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "quant_attention_plugin",
    srcs = ["quant_attention_plugin.cc"],
    hdrs = ["quant_attention_plugin.h"],
    tags = ["manual"],
    deps = [
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "quant_attention_test_graph",
    testonly = True,
    hdrs = ["quant_attention_test_graph.h"],
    tags = ["manual"],
    deps = [
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@flatbuffers",
    ],
)

cc_test(
    name = "quant_attention_graph_test",
    srcs = ["quant_attention_graph_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":quant_attention_test_graph",
        ":tensorrt_graph_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia/trtllm:quant_attention_reference",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_library(
    name = "decode_attention_plugin",
    srcs = ["decode_attention_plugin.cc"],
    hdrs = ["decode_attention_plugin.h"],
    tags = ["manual"],
    deps = [
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "decode_attention_plugin_test",
    srcs = ["decode_attention_plugin_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    deps = [
        ":decode_attention_plugin",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "decode_attention_plugin_serialization_test",
    srcs = ["decode_attention_plugin_serialization_test.cc"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":decode_attention_plugin",
        ":quant_attention_plugin",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "decode_attention_tc128_serialization_test",
    srcs = ["decode_attention_tc128_serialization_test.cc"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":decode_attention_plugin",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "subbyte_gemv_plugin_test",
    srcs = ["subbyte_gemv_plugin_test.cc"],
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
        ":subbyte_gemv_plugin",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# Creation checks, serialized fields and input descriptors of the subbyte GEMV
# plugin for wide scale blocks and zero points: needs no GPU or TensorRT-RTX
# shared library.
cc_test(
    name = "subbyte_gemv_plugin_serialization_test",
    srcs = ["subbyte_gemv_plugin_serialization_test.cc"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":subbyte_gemv_plugin",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "rotated_linear_prologue_plugin_test",
    srcs = ["rotated_linear_prologue_plugin_test.cc"],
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
        ":rotated_linear_prologue_plugin",
        ":subbyte_gemv_plugin",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "//litert/vendors/nvidia/trtllm:rotated_linear_prologue_reference",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "rotated_linear_gemm_group_plugin_test",
    srcs = ["rotated_linear_gemm_group_plugin_test.cc"],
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
        ":rotated_linear_gemm_group_plugin",
        ":subbyte_gemv_plugin",
        "//litert/vendors/nvidia/trtllm:rotated_linear_gemm",
        "//litert/vendors/nvidia/trtllm:rotated_linear_gemm_reference",
        "//litert/vendors/nvidia/trtllm:rotated_linear_prologue_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "concat_last_axis_plugin_test",
    srcs = ["concat_last_axis_plugin_test.cc"],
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
        ":concat_last_axis_plugin",
        ":subbyte_gemv_plugin",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_library(
    name = "weight_store_builder",
    srcs = ["weight_store_builder.cc"],
    hdrs = ["weight_store_builder.h"],
    linkopts = select({
        "//litert:windows": ["psapi.lib"],
        "//conditions:default": [],
    }),
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:windows_compat",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "weight_store_builder_test",
    srcs = ["weight_store_builder_test.cc"],
    tags = ["no_oss"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":weight_store_builder",
        "//litert/c:litert_common",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:windows_compat",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# The segments the builder lays out, filled on the device by the dispatch
# library's weight memory.
cc_test(
    name = "weight_store_builder_gpu_test",
    srcs = ["weight_store_builder_gpu_test.cc"],
    tags = [
        "exclusive",
        "manual",
        "no_oss",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":weight_store_builder",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:cuda_vmm",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/dispatch:weight_store",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# The lines of the compile log that count, per signature, the ops of the kinds
# that share an op code with others (a composite name, a custom code).
cc_library(
    name = "tracked_ops_log",
    hdrs = ["tracked_ops_log.h"],
)

cc_test(
    name = "tracked_ops_log_test",
    srcs = ["tracked_ops_log_test.cc"],
    deps = [
        ":tracked_ops_log",
        "@com_google_googletest//:gtest_main",
    ],
)

# The most auxiliary streams an engine may use, chosen per engine: the engine
# kinds, the variables and their precedence, and the table of defaults.
cc_library(
    name = "aux_stream_policy",
    hdrs = ["aux_stream_policy.h"],
)

cc_test(
    name = "aux_stream_policy_test",
    srcs = ["aux_stream_policy_test.cc"],
    deps = [
        ":aux_stream_policy",
        "@com_google_googletest//:gtest_main",
    ],
)

# What a compilation's weight store needs of the process, and what the plugin
# reports when a graph with "moe" ops is partitioned without it.
cc_library(
    name = "weight_store_policy",
    hdrs = ["weight_store_policy.h"],
)

cc_test(
    name = "weight_store_policy_test",
    srcs = ["weight_store_policy_test.cc"],
    deps = [
        ":weight_store_policy",
        "@com_google_googletest//:gtest_main",
    ],
)

# The "diffusion" partition policy: what the plugin decides differently for
# the graphs of an image generation model. Free of TensorRT.
cc_library(
    name = "diffusion_lowering",
    hdrs = ["diffusion_lowering.h"],
)

cc_test(
    name = "diffusion_lowering_test",
    srcs = ["diffusion_lowering_test.cc"],
    deps = [
        ":diffusion_lowering",
        "@com_google_googletest//:gtest_main",
    ],
)

# Tensor ops the "diffusion" partition policy takes beyond the lists validated
# on language models: rounding, padding, slicing, reversal and pooling. Free
# of TensorRT.
cc_library(
    name = "diffusion_tensor_ops",
    hdrs = ["diffusion_tensor_ops.h"],
)

cc_test(
    name = "diffusion_tensor_ops_test",
    srcs = ["diffusion_tensor_ops_test.cc"],
    deps = [
        ":diffusion_tensor_ops",
        "@com_google_googletest//:gtest_main",
    ],
)

# The filters of the convolutions the plugin lowers: where a filter may come
# from, its layout for TensorRT, and the transposed and depthwise convolutions
# of the "diffusion" partition policy. Free of TensorRT.
cc_library(
    name = "diffusion_conv_weights",
    hdrs = ["diffusion_conv_weights.h"],
    deps = [
        ":diffusion_lowering",
        ":diffusion_tensor_ops",
    ],
)

cc_test(
    name = "diffusion_conv_weights_test",
    srcs = ["diffusion_conv_weights_test.cc"],
    deps = [
        ":diffusion_conv_weights",
        ":diffusion_lowering",
        ":diffusion_tensor_ops",
        "@com_google_googletest//:gtest_main",
    ],
)

# The model of the partition or compile call in progress, through which a
# predicate or lowering over a region op reads its body subgraph.
cc_library(
    name = "region_source",
    hdrs = ["region_source.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/compiler/cc:litert_model",
    ],
)

# Single-element INT32 shlo.scatter and static tfl.broadcast_to matchers,
# without TensorRT.
cc_library(
    name = "element_scatter",
    hdrs = ["element_scatter.h"],
    deps = [
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_element_type",
        "//litert/compiler/cc:litert_model",
    ],
)

cc_test(
    name = "element_scatter_test",
    srcs = ["element_scatter_test.cc"],
    deps = [
        ":element_scatter",
        ":quant_attention_test_graph",
        ":region_source",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

# Where a windowed router is anchored ahead of the trunk between it and its
# MoE layer: a plan over the layer graph, without TensorRT types.
cc_library(
    name = "windowed_router_anchor",
    hdrs = ["windowed_router_anchor.h"],
)

cc_test(
    name = "windowed_router_anchor_test",
    srcs = ["windowed_router_anchor_test.cc"],
    deps = [
        ":windowed_router_anchor",
        "@com_google_googletest//:gtest_main",
    ],
)

# The model of the partition call in progress, through which a predicate over
# a composite reads its decomposition.
cc_library(
    name = "decomposition_source",
    hdrs = ["decomposition_source.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/compiler/cc:litert_model",
    ],
)

# The odml.rotated_linear composite: what the plugin decides about it without
# TensorRT.
cc_library(
    name = "rotated_linear_op",
    hdrs = ["rotated_linear_op.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_element_type",
        "//litert/compiler/cc:litert_model",
        "//litert/compiler/cc:litert_op_options",
        "@flatbuffers",
    ],
)

# The decompositions of that composite that the plugin lowers.
cc_library(
    name = "rotated_linear_decomposition",
    hdrs = ["rotated_linear_decomposition.h"],
    deps = [
        ":decomposition_source",
        ":rotated_linear_op",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc:litert_element_type",
        "//litert/cc/internal:litert_tfl_types",
        "//litert/compiler/cc:litert_model",
    ],
)

# Small models with one such composite and its decomposition, loaded as LiteRT
# loads a model file.
cc_library(
    name = "rotated_linear_test_model",
    testonly = True,
    hdrs = ["rotated_linear_test_model.h"],
    deps = [
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/core/model:model_load",
        "//litert/vendors/nvidia/tools:tflite_builder",
        "//tflite/schema:schema_fbs",
        "@flatbuffers",
    ],
)

cc_test(
    name = "rotated_linear_op_test",
    srcs = ["rotated_linear_op_test.cc"],
    deps = [
        ":rotated_linear_op",
        ":rotated_linear_reference",
        ":rotated_linear_test_model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

cc_test(
    name = "rotated_linear_decomposition_test",
    srcs = ["rotated_linear_decomposition_test.cc"],
    deps = [
        ":decomposition_source",
        ":rotated_linear_decomposition",
        ":rotated_linear_op",
        ":rotated_linear_test_model",
        "//litert/c:litert_op_code",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

# The composite computed on the host as its definition gives it: what the
# tests hold the engine's results to.
cc_library(
    name = "rotated_linear_reference",
    hdrs = ["rotated_linear_reference.h"],
)

cc_test(
    name = "rotated_linear_reference_test",
    srcs = ["rotated_linear_reference_test.cc"],
    deps = [
        ":rotated_linear_reference",
        "@com_google_googletest//:gtest_main",
    ],
)

# The models and inputs of rotated_linear_graph_test and what the reference
# expects of them, without TensorRT.
cc_library(
    name = "rotated_linear_graph_cases",
    testonly = True,
    hdrs = ["rotated_linear_graph_cases.h"],
    deps = [
        ":rotated_linear_reference",
        ":rotated_linear_test_model",
        "//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "rotated_linear_graph_cases_test",
    srcs = ["rotated_linear_graph_cases_test.cc"],
    deps = [
        ":decomposition_source",
        ":rotated_linear_decomposition",
        ":rotated_linear_graph_cases",
        ":rotated_linear_op",
        ":rotated_linear_reference",
        ":rotated_linear_test_model",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

# The lowering of the odml.rotated_linear composite, run on a GPU. Its
# switches are read once per process, hence a target for each setting: the
# three forms of dynamic_int8, the product in TensorRT's layers in place of
# the CUDA kernels, and the composite declined.
[
    cc_test(
        name = "rotated_linear_graph" + suffix + "_test",
        srcs = ["rotated_linear_graph_test.cc"],
        env = env,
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
            ":decomposition_source",
            ":rotated_linear_graph_cases",
            ":rotated_linear_op",
            ":rotated_linear_prologue_plugin",
            ":rotated_linear_reference",
            ":rotated_linear_test_model",
            ":tensorrt_graph_builder",
            ":weight_store_builder",
            "//litert/c/internal:litert_compiler_context",
            "//litert/compiler/cc:litert_model",
            "//litert/core/model",
            "//litert/vendors/nvidia:tensorrt_logger",
            "//litert/vendors/nvidia:windows_compat",
            "//litert/vendors/nvidia/trtllm:rotated_linear_gemm",
            "//tflite/schema:schema_fbs",
            "@com_google_absl//absl/debugging:leak_check",
            "@com_google_googletest//:gtest_main",
            "@local_cuda//:cuda_headers",
            "@local_cuda//:cuda_runtime",
            "@local_tensorrt_rtx//:tensorrt_rtx_headers",
            "@local_tensorrt_rtx//:tensorrt_rtx_stub",
        ],
    )
    for suffix, env in [
        (
            "",
            {
                "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
                "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
            },
        ),
        (
            "_reference_form",
            {
                "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
                "LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_DYNAMIC_INT8": "reference",
                "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
            },
        ),
        (
            "_float_form",
            {
                "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
                "LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_DYNAMIC_INT8": "float",
                "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
            },
        ),
        (
            "_tensorrt_product",
            {
                "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
                "LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS": "0",
                "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
            },
        ),
        (
            "_off",
            {
                "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
                "LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR": "0",
                "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
            },
        ),
        (
            "_prologue_off",
            {
                "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
                "LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_PROLOGUE": "0",
                "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
            },
        ),
    ]
]

cc_test(
    name = "rotated_linear_gemm_group_graph_test",
    srcs = ["rotated_linear_gemm_group_graph_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":rotated_linear_gemm_group_plugin",
        ":rotated_linear_graph_cases",
        ":rotated_linear_reference",
        ":rotated_linear_test_model",
        ":tensorrt_graph_builder",
        ":weight_store_builder",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/core/model:model_load",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/trtllm:rotated_linear_gemm",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# Whole-graph CUDA graph capture tests for odml.rotated_linear, isolating each
# lowered construct under TensorRT-RTX's kWHOLE_GRAPH_CAPTURE strategy.
[
    cc_test(
        name = "rotated_linear_graph_capture" + suffix + "_test",
        srcs = ["rotated_linear_graph_capture_test.cc"],
        env = env,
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
            ":decomposition_source",
            ":rotated_linear_graph_cases",
            ":rotated_linear_op",
            ":rotated_linear_prologue_plugin",
            ":rotated_linear_reference",
            ":rotated_linear_test_model",
            ":tensorrt_graph_builder",
            "//litert/c/internal:litert_compiler_context",
            "//litert/compiler/cc:litert_model",
            "//litert/core/model",
            "//litert/vendors/nvidia:tensorrt_logger",
            "//litert/vendors/nvidia/trtllm:rotated_linear_gemm",
            "//tflite/schema:schema_fbs",
            "@com_google_absl//absl/debugging:leak_check",
            "@com_google_googletest//:gtest_main",
            "@local_cuda//:cuda_headers",
            "@local_cuda//:cuda_runtime",
            "@local_tensorrt_rtx//:tensorrt_rtx_headers",
            "@local_tensorrt_rtx//:tensorrt_rtx_stub",
        ],
    )
    for suffix, env in [
        (
            "",
            {
                "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
                "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
            },
        ),
        (
            "_float_form",
            {
                "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
                "LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_DYNAMIC_INT8": "float",
                "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
            },
        ),
    ]
]

cc_library(
    name = "tensorrt_graph_builder",
    srcs = [
        "slot_network.cc",
        "tensorrt_graph_builder.cc",
    ],
    hdrs = [
        "slot_network.h",
        "tensorrt_graph_builder.h",
    ],
    tags = ["manual"],
    textual_hdrs = [
        "blockwise_int8_fc_lowering.inc",
        "diffusion_conv_lowering.inc",
        "diffusion_tensor_ops_lowering.inc",
        "float_prefill_attention_lowering.inc",
        "hc_inject_norm_lowering.inc",
        "lut_moe_plugin_lowering.inc",
        "moe_ext_lowering.inc",
        "nemochonk_ops_lowering.inc",
        "rotated_linear_lowering.inc",
        "scaled_dot_product_attention_lowering.inc",
        "windowed_moe_lowering.inc",
    ],
    deps = [
        ":argmax_head",
        ":argmax_plugin",
        ":aux_stream_policy",
        ":blockwise_fc_weights",
        ":blockwise_int8_fc",
        ":cache_extension",
        ":cache_update_plugin",
        ":concat_last_axis_plugin",
        ":decode_attention_plugin",
        ":diffusion_conv_weights",
        ":diffusion_lowering",
        ":diffusion_tensor_ops",
        ":dsa_plugin",
        ":element_scatter",
        ":factorized_mlp_form",
        ":float_fused_attention",
        ":float_head_chunks",
        ":float_ring_fused_sdpa",
        ":gated_delta_plugin",
        ":gated_delta_rotated_join",
        ":gated_delta_row_states",
        ":gdp3_plugin",
        ":grouped_batch_matmul",
        ":grouped_prefill_attention",
        ":hc_inject_norm_match",
        ":hyper_connection_plugin",
        ":int8_cache_sdpa",
        ":int8_cache_write_plugin",
        ":int8_swiglu_match",
        ":kronecker_rotation_plugin",
        ":kv_row_cast",
        ":logits_rows",
        ":lut_linear_plugin",
        ":lut_moe_plugin",
        ":lut_moe_plugin_fields",
        ":lut_moe_plugin_op",
        ":mamba2_lowering",
        ":mamba2_match",
        ":mamba2_plugin",
        ":moe_ext_op",
        ":moe_input_rotation",
        ":moe_plugin",
        ":moe_scale_blocks",
        ":ple_tail_plugin",
        ":prefill_chunk_values",
        ":qkv_norm_rope_plugin",
        ":qsa_attention_plugin",
        ":qsa_position_preamble",
        ":quant_attention_plugin",
        ":quant_linear_plugin",
        ":region_source",
        ":rotated_linear_decomposition",
        ":rotated_linear_gemm_group_plugin",
        ":rotated_linear_op",
        ":rotated_linear_prologue_plugin",
        ":scaled_dot_product_attention",
        ":shared_kv_heads_match",
        ":slot_plugins",
        ":state_readers",
        ":subbyte_gemv_plugin",
        ":weight_store_builder",
        ":wide_residual_plugin",
        ":windowed_moe_op",
        ":windowed_moe_plugin",
        ":windowed_router_anchor",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/cc/internal:litert_tfl_types",
        "//litert/compiler/cc:litert_model",
        "//litert/compiler/cc:litert_op_options",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:memory_profile",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia/experimental/megakernel:megakernel_lowering",
        "//litert/vendors/nvidia/experimental/megakernel:megakernel_plugin",
        "//litert/vendors/nvidia/trtllm:clamped_relu_square",
        "//litert/vendors/nvidia/trtllm:dsa_kernels",
        "//litert/vendors/nvidia/trtllm:gdp3_wide_residual_kernels",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "//litert/vendors/nvidia/trtllm:lut_linear_formats",
        "//litert/vendors/nvidia/trtllm:mamba2_block_params",
        "//litert/vendors/nvidia/trtllm:qsa_kernels",
        "//litert/vendors/nvidia/trtllm:rotated_linear_gemm",
        "//litert/vendors/nvidia/trtllm:rotated_linear_gemm_reference",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/types:span",
        "@local_cuda//:cuda_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "weight_holder_calibration",
    srcs = ["weight_holder_calibration.cc"],
    hdrs = ["weight_holder_calibration.h"],
    tags = ["manual"],
    deps = [
        ":tensorrt_graph_builder",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/vendors/nvidia:cuda_vmm",
        "//litert/vendors/nvidia:tensorrt_features",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia:windows_compat",
        "@com_google_absl//absl/types:span",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

# Single-op graphs of the shapes of a FLUX.2 export and scalar reference loops
# shared between the build-only and GPU numeric tests.
cc_library(
    name = "flux_lowering_test_graphs",
    testonly = True,
    hdrs = ["flux_lowering_test_graphs.h"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":diffusion_lowering",
        ":tensorrt_graph_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:windows_compat",
        "//tflite/schema:schema_fbs",
    ],
)

# Graphs of one tensor op or convolution of the diffusion partition policy
# (diffusion_tensor_ops.h, diffusion_conv_weights.h) and scalar reference
# loops, shared between the partition, build-only and GPU numeric tests.
cc_library(
    name = "diffusion_ops_test_graphs",
    testonly = True,
    hdrs = ["diffusion_ops_test_graphs.h"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":diffusion_lowering",
        ":tensorrt_graph_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:windows_compat",
        "//tflite/schema:schema_fbs",
    ],
)

# Builds plans for graphs of one tensor op or convolution of the diffusion
# partition policy. Build only: it needs the TensorRT-RTX library (run the
# binary with the library on LD_LIBRARY_PATH) and no GPU.
cc_test(
    name = "diffusion_ops_build_test",
    srcs = ["diffusion_ops_build_test.cc"],
    tags = [
        "exclusive",
        "manual",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":diffusion_ops_test_graphs",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# Runs plans built for graphs of one tensor op or convolution of the diffusion
# partition policy on a GPU and compares each output with its scalar C++
# reference.
cc_test(
    name = "diffusion_ops_gpu_test",
    srcs = ["diffusion_ops_gpu_test.cc"],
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
        ":diffusion_ops_test_graphs",
        ":tensorrt_graph_builder",
        "//litert/vendors/nvidia:tensorrt_logger",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# Builds plans for single-op graphs of the shapes of a FLUX.2 export under the
# diffusion partition policy. Build only: it needs the TensorRT-RTX library
# (run the binary with the library on LD_LIBRARY_PATH) and no GPU.
cc_test(
    name = "flux_lowering_build_test",
    srcs = ["flux_lowering_build_test.cc"],
    tags = [
        "exclusive",
        "manual",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":flux_lowering_test_graphs",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# Executes plans built for single-op graphs of the shapes of a FLUX.2 export
# under the diffusion partition policy on a GPU and compares each output with
# its scalar C++ reference (C3c).
cc_test(
    name = "flux_lowering_gpu_test",
    srcs = ["flux_lowering_gpu_test.cc"],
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
        ":flux_lowering_test_graphs",
        ":tensorrt_graph_builder",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model:model_load",
        "//litert/vendors/nvidia:tensorrt_logger",
        "@com_google_absl//absl/flags:flag",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# Builds one block of a single-stream diffusion transformer under the
# diffusion partition policy, in each form of its weights and under each of a
# few sets of environment variables, runs it on a GPU and prints its time, the
# time of each of its layers and the engine information. --bench_build_only
# stops after the builds and needs no GPU.
cc_test(
    name = "diffusion_block_bench_gpu_test",
    srcs = ["diffusion_block_bench_gpu_test.cc"],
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
        ":diffusion_lowering",
        ":flux_lowering_test_graphs",
        ":tensorrt_graph_builder",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model:model_load",
        "//litert/vendors/nvidia:tensorrt_logger",
        "@com_google_absl//absl/flags:flag",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "tensorrt_graph_builder_test",
    srcs = ["tensorrt_graph_builder_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS": "0",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":int8_cache_sdpa",
        ":moe_plugin",
        ":quant_attention_test_graph",
        ":tensorrt_graph_builder",
        ":weight_holder_calibration",
        ":weight_store_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia:windows_compat",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "quant_linear_lowering_test",
    srcs = ["quant_linear_lowering_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS": "0",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":tensorrt_graph_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "//litert/vendors/nvidia/trtllm:quant_linear_reference",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "tensorrt_graph_builder_real_rows_off_test",
    srcs = ["tensorrt_graph_builder_test.cc"],
    # The int8 GEMM's outlier dims over every row of a chunk, padding included:
    # the rollback the switch keeps (read once per process, hence a target).
    # The define gives the test its expectation; a filter that selects no
    # test fails.
    args = if_google(
        [
            "--gunit_fail_if_no_test_selected",
            "--gunit_filter=TensorRtGraphBuilderTest.CudaGemmReadsThePrefillPositions",
        ],
        [
            "--gtest_fail_if_no_test_selected",
            "--gtest_filter=TensorRtGraphBuilderTest.CudaGemmReadsThePrefillPositions",
        ],
    ),
    env = {
        "LITERT_NVIDIA_GEMM_INT8_REAL_ROWS": "0",
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS": "0",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
    local_defines = ["LITERT_NVIDIA_TEST_REAL_ROWS_OFF"],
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
        ":int8_cache_sdpa",
        ":moe_plugin",
        ":quant_attention_test_graph",
        ":tensorrt_graph_builder",
        ":weight_holder_calibration",
        ":weight_store_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia:windows_compat",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "compiler_plugin_test",
    srcs = ["compiler_plugin_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "1",
    },
    # The test declares the plugin's entry point as an import on Windows
    # (LITERT_CAPI_EXPORT outside the library), and an import alone does not
    # make the linker load the plugin's object from its static library:
    # naming the symbol does, and the import then resolves to it.
    linkopts = select({
        "//litert:windows": ["/INCLUDE:LiteRtCompilerPluginQueryInterface"],
        "//conditions:default": [],
    }),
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
        ":compiler_plugin",
        ":quant_attention_test_graph",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c:litert_opaque_options",
        "//litert/c:litert_options",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/model",
        "//litert/vendors/c:litert_compiler_plugin",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:windows_compat",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

# What the plugin reports under the diffusion partition policy. It needs the
# TensorRT-RTX library (run the binary with the library on LD_LIBRARY_PATH)
# and no GPU.
cc_test(
    name = "diffusion_plugin_test",
    srcs = ["diffusion_plugin_test.cc"],
    # As for compiler_plugin_test: naming the entry point makes the Windows
    # linker load the plugin's object from its static library.
    linkopts = select({
        "//litert:windows": ["/INCLUDE:LiteRtCompilerPluginQueryInterface"],
        "//conditions:default": [],
    }),
    tags = [
        "exclusive",
        "manual",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":compiler_plugin",
        ":diffusion_lowering",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/core/model",
        "//litert/vendors/c:litert_compiler_plugin",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:windows_compat",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

# TFLite's ROUND as nvinfer1::UnaryOperation::kROUND: what the builder and the
# partition policy take of it (host cases), and its values in an engine (GPU
# cases). Like every binary that links the TensorRT-RTX loader, it starts only
# where libtensorrt_rtx.so is; tfl_round_lowering_host_test below runs the
# host cases anywhere.
cc_test(
    name = "tfl_round_lowering_test",
    srcs = ["tfl_round_lowering_test.cc"],
    # As for compiler_plugin_test: naming the entry point makes the Windows
    # linker load the plugin's object from its static library.
    linkopts = select({
        "//litert:windows": ["/INCLUDE:LiteRtCompilerPluginQueryInterface"],
        "//conditions:default": [],
    }),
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
        ":compiler_plugin",
        ":tensorrt_graph_builder",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/c:litert_compiler_plugin",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia:windows_compat",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# The plugin's source without the TensorRT-RTX loader, for a test that
# provides TensorRT's entry points itself. Keep its deps those of
# :compiler_plugin, less tensorrt_rtx_stub.
cc_library(
    name = "compiler_plugin_without_tensorrt_stub",
    testonly = True,
    srcs = ["compiler_plugin.cc"],
    hdrs = ["//litert/vendors/c:litert_compiler_plugin.h"],
    local_defines = select({
        "//litert:windows": ["LITERT_COMPILE_LIBRARY"],
        "//conditions:default": [],
    }),
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    visibility = ["//visibility:private"],
    deps = [
        ":cache_extension",
        ":hat_weights",
        ":moe_ext_op",
        ":partition_filter",
        ":patch_embedding",
        ":product_groups",
        ":region_source",
        ":vision_pooling_ops",
        ":argmax_head",
        ":aux_stream_policy",
        ":decomposition_source",
        ":diffusion_lowering",
        ":lut_moe_plugin_op",
        ":qsa_position_preamble",
        ":shared_kv_heads_match",
        ":state_readers",
        ":tensorrt_graph_builder",
        ":tracked_ops_log",
        ":weight_holder_calibration",
        ":weight_store_builder",
        ":weight_store_policy",
        ":windowed_moe_op",
        ":windowed_router_anchor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings:string_view",
        # Needed at dlopen time (flatbuffers::ClassicLocale).
        "@flatbuffers",  # keep
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "//litert/c:litert_builder_header",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_compiler_context",
        "//litert/c/internal:litert_weight_stream_sources",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_c_types_printing",
        "//litert/compiler/cc:litert_model",
        "//litert/core:filesystem",
        "//litert/vendors/c:litert_compiler_plugin",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:cuda_vmm",
        "//litert/vendors/nvidia:memory_profile",
        "//litert/vendors/nvidia:tensorrt_runtime",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/experimental/megakernel:megakernel_lowering",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

# The host cases of tfl_round_lowering_test.cc, in a binary that starts
# without libtensorrt_rtx.so and without a GPU: under the define the test
# provides TensorRT's entry points, of which only the plugin registry and the
# version queries answer.
cc_test(
    name = "tfl_round_lowering_host_test",
    srcs = ["tfl_round_lowering_test.cc"],
    linkopts = select({
        "//litert:windows": ["/INCLUDE:LiteRtCompilerPluginQueryInterface"],
        "//conditions:default": [],
    }),
    local_defines = ["LITERT_NVIDIA_TEST_WITHOUT_TENSORRT"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":compiler_plugin_without_tensorrt_stub",
        ":tensorrt_graph_builder",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/c:litert_compiler_plugin",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/nvidia:windows_compat",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

# What LiteRtCompilerPluginPartition selects, in a binary that starts without
# libtensorrt_rtx.so and without a GPU (it provides TensorRT's entry points as
# tfl_round_lowering_host_test does): of graphs built in the test, and of the
# .tflite files named in LITERT_NVIDIA_PARTITION_REPORT_MODELS, for which it
# prints the selected ops, the islands and the ops left on the CPU.
cc_test(
    name = "diffusion_partition_report_host_test",
    srcs = ["diffusion_partition_report_host_test.cc"],
    linkopts = select({
        "//litert:windows": ["/INCLUDE:LiteRtCompilerPluginQueryInterface"],
        "//conditions:default": [],
    }),
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":compiler_plugin_without_tensorrt_stub",
        ":diffusion_ops_test_graphs",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc/internal:litert_c_types_printing",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/core/model:buffer_manager",
        "//litert/core/model:model_load",
        "//litert/vendors/c:litert_compiler_plugin",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/nvidia:windows_compat",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

litert_dynamic_lib(
    name = "compiler_plugin",
    srcs = ["compiler_plugin.cc"],
    hdrs = ["//litert/vendors/c:litert_compiler_plugin.h"],
    export_litert_only = True,
    linkopts = select({
        "//litert:windows": [],
        "//conditions:default": [
            "-Wl,-rpath,$$ORIGIN",
            "-Wl,-rpath,/usr/lib/x86_64-linux-gnu",
        ],
    }),
    local_defines = select({
        "//litert:windows": ["LITERT_COMPILE_LIBRARY"],
        "//conditions:default": [],
    }),
    shared_lib_name = "compiler_plugin_so",
    so_name = "libLiteRtCompilerPlugin_Nvidia.so",
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    visibility = [
        "//litert:__subpackages__",
        "//litert:litert_friends",
    ],
    deps = [
        ":argmax_head",
        ":aux_stream_policy",
        ":cache_extension",
        ":decomposition_source",
        ":diffusion_lowering",
        ":hat_weights",
        ":moe_ext_op",
        ":partition_filter",
        ":patch_embedding",
        ":product_groups",
        ":lut_moe_plugin_op",
        ":qsa_position_preamble",
        ":region_source",
        ":shared_kv_heads_match",
        ":state_readers",
        ":tensorrt_graph_builder",
        ":tracked_ops_log",
        ":vision_pooling_ops",
        ":weight_holder_calibration",
        ":weight_store_builder",
        ":weight_store_policy",
        ":windowed_moe_op",
        ":windowed_router_anchor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings:string_view",
        # Needed at dlopen time (flatbuffers::ClassicLocale).
        "@flatbuffers",  # keep
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "//litert/c:litert_builder_header",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_compiler_context",
        "//litert/c/internal:litert_weight_stream_sources",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_c_types_printing",
        "//litert/compiler/cc:litert_model",
        "//litert/core:filesystem",
        "//litert/vendors/c:litert_compiler_plugin",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:cuda_vmm",
        "//litert/vendors/nvidia:memory_profile",
        "//litert/vendors/nvidia:tensorrt_runtime",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/experimental/megakernel:megakernel_lowering",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_library(
    name = "qsa_attention_plugin",
    srcs = [
        "general_attention_plugin.cc",
        "qsa_attention_plugin.cc",
    ],
    hdrs = [
        "general_attention_plugin.h",
        "plugin_fields.h",
        "qsa_attention_plugin.h",
    ],
    tags = ["manual"],
    deps = [
        "//litert/vendors/nvidia/trtllm:qsa_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "qsa_attention_plugin_test",
    srcs = ["qsa_attention_plugin_test.cc"],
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
        ":qsa_attention_plugin",
        "//litert/vendors/nvidia/trtllm:qsa_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "qsa_graph_test",
    srcs = ["qsa_graph_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":quant_attention_test_graph",
        ":tensorrt_graph_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/trtllm:qsa_kernels",
        "//litert/vendors/nvidia/trtllm:qsa_reference",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# The ops of a position preamble through the graph builder: the INT32 SIGN's
# lowering, and SELECT and table lookups by it.
cc_test(
    name = "qsa_position_preamble_graph_test",
    srcs = ["qsa_position_preamble_graph_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":qsa_position_preamble",
        ":quant_attention_test_graph",
        ":tensorrt_graph_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia/trtllm:qsa_reference",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "gated_delta_plugin_test",
    srcs = ["gated_delta_plugin_test.cc"],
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
        ":gated_delta_plugin",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# The Gated DeltaNet composites of an exported graph through the graph
# builder and their plugins.
cc_test(
    name = "gated_delta_block_graph_test",
    srcs = ["gated_delta_block_graph_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":quant_attention_test_graph",
        ":tensorrt_graph_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/trtllm:gated_delta_reference",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "//litert/vendors/nvidia/trtllm:qsa_reference",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "general_attention_graph_test",
    srcs = ["general_attention_graph_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":quant_attention_test_graph",
        ":tensorrt_graph_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia/trtllm:qsa_reference",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# odml.fused_sdpa_cache_update over float ring caches kept in place
# (float_fused_attention.h), as a graph holds it: the engine's cache contract
# and its steps against the composite's host reference.
cc_test(
    name = "float_fused_attention_graph_test",
    srcs = ["float_fused_attention_graph_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":float_fused_attention",
        ":quant_attention_test_graph",
        ":tensorrt_graph_builder",
        "//litert/c:litert_model_types",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia/trtllm:qsa_reference",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# Grouped BATCH_MATMUL rewrite (grouped_batch_matmul.h): numerical parity with
# the unrewritten lowering and bounded workspace memory (no M-fold weight
# replication).
cc_test(
    name = "grouped_batch_matmul_graph_test",
    srcs = ["grouped_batch_matmul_graph_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":quant_attention_test_graph",
        ":tensorrt_graph_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# BROADCAST_TO and single-element shlo.scatter (element_scatter.h): lowering
# accuracy and cache-extension partition policy gating.
cc_test(
    name = "broadcast_scatter_graph_test",
    srcs = ["broadcast_scatter_graph_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
    # Same Windows import-link rule as compiler_plugin_test.
    linkopts = select({
        "//litert:windows": ["/INCLUDE:LiteRtCompilerPluginQueryInterface"],
        "//conditions:default": [],
    }),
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
        ":compiler_plugin",  # buildcleaner: keep
        ":element_scatter",
        ":region_source",
        ":tensorrt_graph_builder",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/c:litert_compiler_plugin",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# odml.sdpa_transposed over read-only caches extended by rows of the graph's
# own (cache_extension.h), as a graph holds it: the engine's cache contract
# and its attention against the host reference.
cc_test(
    name = "cache_extension_graph_test",
    srcs = ["cache_extension_graph_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":cache_extension",
        ":quant_attention_test_graph",
        ":tensorrt_graph_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia/trtllm:qsa_reference",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# A vocabulary head with float weights above the byte cap
# (float_head_chunks.h), as a graph holds it: its logits over row ranges of
# the weights against the host's.
cc_test(
    name = "float_head_graph_test",
    srcs = ["float_head_graph_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "bf16",
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS": "0",
    },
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
        ":float_head_chunks",
        ":quant_attention_test_graph",
        ":tensorrt_graph_builder",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# The plugin layers of a batched decode step that serve every sequence slot
# in one launch (the "slots twins" of the single-sequence step's plugins).
cc_library(
    name = "slot_plugins",
    srcs = ["slot_plugins.cc"],
    hdrs = ["slot_plugins.h"],
    tags = ["manual"],
    deps = [
        ":moe_plugin",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "//litert/vendors/nvidia/trtllm:slot_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
    alwayslink = 1,
)

cc_test(
    name = "slot_plugins_test",
    srcs = ["slot_plugins_test.cc"],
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
        ":decode_attention_plugin",
        ":int8_cache_write_plugin",
        ":qkv_norm_rope_plugin",
        ":slot_plugins",
        ":subbyte_gemv_plugin",  # TensorRT-RTX addPluginV3 compatibility header.
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "//litert/vendors/nvidia/trtllm:slot_test_util",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# Pure host predicate recognizing grouped-query prefill attention over float
# (FP16-stored) KV caches at head depth 128, without TensorRT.
cc_library(
    name = "grouped_prefill_attention",
    hdrs = ["grouped_prefill_attention.h"],
)

cc_test(
    name = "grouped_prefill_attention_test",
    srcs = ["grouped_prefill_attention_test.cc"],
    deps = [
        ":grouped_prefill_attention",
        "@com_google_googletest//:gtest_main",
    ],
)

# Pure host predicate locating the chunk's own values, as rows, in a prefill
# attention block over a ring cache, without TensorRT.
cc_library(
    name = "prefill_chunk_values",
    hdrs = ["prefill_chunk_values.h"],
)

cc_test(
    name = "prefill_chunk_values_test",
    srcs = ["prefill_chunk_values_test.cc"],
    deps = [
        ":prefill_chunk_values",
        "@com_google_googletest//:gtest_main",
    ],
)

# Pure host predicate recognizing odml.fused_sdpa_cache_update over float
# (FP16-stored) ring KV caches at head depth 128, without TensorRT.
cc_library(
    name = "float_ring_fused_sdpa",
    hdrs = ["float_ring_fused_sdpa.h"],
)

cc_test(
    name = "float_ring_fused_sdpa_test",
    srcs = ["float_ring_fused_sdpa_test.cc"],
    deps = [
        ":float_ring_fused_sdpa",
        "@com_google_googletest//:gtest_main",
    ],
)

# Pure host predicate recognizing the CAST to FLOAT16 between a layer's
# FLOAT32 key or value rows and their cache update, without TensorRT.
cc_library(
    name = "kv_row_cast",
    hdrs = ["kv_row_cast.h"],
)

cc_test(
    name = "kv_row_cast_test",
    srcs = ["kv_row_cast_test.cc"],
    deps = [
        ":kv_row_cast",
        "@com_google_googletest//:gtest_main",
    ],
)

# Symmetric blockwise INT8 weights of a fully connected op (no zero points),
# host-folded into float compute constants. Free of TensorRT.
cc_library(
    name = "blockwise_int8_fc",
    hdrs = ["blockwise_int8_fc.h"],
    deps = [
        ":diffusion_lowering",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "blockwise_int8_fc_test",
    srcs = ["blockwise_int8_fc_test.cc"],
    deps = [
        ":blockwise_int8_fc",
        ":diffusion_lowering",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# Pure host predicate recognizing unmasked 3-input float
# odml.scaled_dot_product_attention composites for the tiled general attention
# CUDA plugin, without TensorRT.
cc_library(
    name = "scaled_dot_product_attention",
    hdrs = ["scaled_dot_product_attention.h"],
)

cc_test(
    name = "scaled_dot_product_attention_test",
    srcs = ["scaled_dot_product_attention_test.cc"],
    deps = [
        ":scaled_dot_product_attention",
        "@com_google_googletest//:gtest_main",
    ],
)

# Pure-host matcher and validator for odml.windowed_router_select and
# odml.windowed_moe (custom and composite forms), zero TensorRT or CUDA deps.
cc_library(
    name = "windowed_moe_op",
    hdrs = ["windowed_moe_op.h"],
    deps = [
        ":moe_ext_encoding",
        ":moe_scale_blocks",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_weight_stream_sources",
        "//litert/cc:litert_element_type",
        "//litert/compiler/cc:litert_model",
        "//litert/compiler/cc:litert_op_options",
        "//weight_loader/streaming:expert_record_layout",
        "//weight_loader/streaming:stream_packing",
        "//weight_loader/streaming:windowed_op_schema",
    ],
)

cc_test(
    name = "windowed_moe_op_test",
    srcs = ["windowed_moe_op_test.cc"],
    deps = [
        ":windowed_moe_op",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_compiler_context",
        "//litert/c/internal:litert_weight_stream_sources",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "//weight_loader/streaming:expert_record_layout",
        "//weight_loader/streaming:stream_packing",
        "//weight_loader/streaming:windowed_op_schema",
        "@com_google_googletest//:gtest_main",
    ],
)

# TensorRT-RTX IPluginV3 plugins for sliding-window lookahead MoE.
cc_library(
    name = "windowed_moe_plugin",
    srcs = ["windowed_moe_plugin.cc"],
    hdrs = ["windowed_moe_plugin.h"],
    tags = ["manual"],
    deps = [
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        # copybara:uncomment "//third_party/gpus/cuda:nvtx_headers",
        "//litert/c:litert_common",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "//litert/vendors/nvidia/trtllm:moe_stream_instrumentation",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
        "//litert/vendors/nvidia/trtllm:windowed_moe",
        "//weight_loader/streaming:expert_record_layout",
    ],
    alwayslink = 1,
)

# Serialization and schema validation tests: no GPU or TensorRT .so required.
cc_test(
    name = "windowed_moe_plugin_serialization_test",
    srcs = ["windowed_moe_plugin_serialization_test.cc"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":windowed_moe_plugin",
        "//weight_loader/streaming:expert_record_layout",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

# Header-only TensorRT-RTX addPluginV3 compatibility helper (avoids pulling
# gemma4_head_kernels_cuda into standalone plugin tests).
cc_library(
    name = "tensorrt_rtx_plugin_compat",
    hdrs = ["tensorrt_rtx_plugin_compat.h"],
    tags = ["manual"],
    deps = [
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "windowed_moe_plugin_test",
    srcs = ["windowed_moe_plugin_test.cc"],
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
        ":tensorrt_rtx_plugin_compat",
        ":windowed_moe_plugin",
        "//litert/cc:litert_expected",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia/dispatch:moe_stream_session_cuda",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
        "//weight_loader/streaming:expert_record_layout",
        "//weight_loader/streaming:expert_record_source",
        "//weight_loader/streaming:fake_expert_record_source",
        "//weight_loader/streaming:io_executor",
        "//weight_loader/streaming:synthetic_expert_bank",
        "//weight_loader/streaming:windowed_moe_reference",
        "//weight_loader/streaming:windowed_op_schema",
        "//weight_loader/streaming:windowed_router",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "windowed_moe_graph_test",
    srcs = ["windowed_moe_graph_test.cc"],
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
        ":tensorrt_graph_builder",
        ":windowed_moe_op",
        ":windowed_moe_plugin",
        ":windowed_router_anchor",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/dispatch:moe_stream_session_cuda",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
        "//tflite/schema:schema_fbs",
        "//weight_loader/streaming:expert_record_layout",
        "//weight_loader/streaming:expert_record_source",
        "//weight_loader/streaming:fake_expert_record_source",
        "//weight_loader/streaming:io_executor",
        "//weight_loader/streaming:stream_packing",
        "//weight_loader/streaming:synthetic_expert_bank",
        "//weight_loader/streaming:windowed_moe_reference",
        "//weight_loader/streaming:windowed_op_schema",
        "//weight_loader/streaming:windowed_router",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# BEGIN SMOE LANE 2
cc_library(
    name = "lut_moe_plugin_fields",
    hdrs = ["lut_moe_plugin_fields.h"],
    deps = ["//litert/vendors/nvidia/trtllm:lut_linear_formats"],
)

cc_test(
    name = "lut_moe_plugin_host_test",
    srcs = ["lut_moe_plugin_host_test.cc"],
    deps = [
        ":lut_moe_plugin_fields",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "lut_linear_plugin_host_test",
    srcs = ["lut_linear_plugin_host_test.cc"],
    deps = [
        ":lut_moe_plugin_fields",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "lut_moe_plugin_test",
    srcs = ["lut_moe_plugin_test.cc"],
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
        ":lut_moe_plugin",
        ":lut_moe_plugin_fields",
        ":subbyte_gemv_plugin",  # TensorRT-RTX addPluginV3 compatibility header.
        "//litert/vendors/nvidia/trtllm:lut_linear_formats",
        "//litert/vendors/nvidia/trtllm:moe_cache_class_lru",
        "//litert/vendors/nvidia/trtllm:moe_cache_kernels",
        "//litert/vendors/nvidia/trtllm:moe_cache_layout",
        "//litert/vendors/nvidia/trtllm:moe_cache_test_service",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# Shared by the compiler and its host-only validation tests. No TensorRT or
# CUDA runtime dependency, including at static initialization.
cc_library(
    name = "lut_moe_plugin_op",
    hdrs = ["lut_moe_plugin_op.h"],
    deps = [
        ":lut_moe_plugin_fields",
        ":windowed_moe_op",
        "//litert/c:litert_common",
        "//litert/cc:litert_element_type",
        "//litert/compiler/cc:litert_model",
        "//weight_loader/streaming:lut_moe_record_layout",
        "//weight_loader/streaming:lut_op_schema",
        "//weight_loader/streaming:stream_packing",
    ],
)

cc_library(
    name = "lut_moe_plugin_test_graph",
    testonly = 1,
    hdrs = ["lut_moe_plugin_test_graph.h"],
    tags = ["manual"],
    deps = [
        ":windowed_moe_op",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia:windows_compat",
        "//tflite/schema:schema_fbs",
        "//weight_loader/streaming:lut_moe_record_layout",
        "//weight_loader/streaming:lut_op_schema",
        "//weight_loader/streaming:stream_packing",
    ],
)

cc_test(
    name = "lut_moe_plugin_lowering_host_test",
    srcs = ["lut_moe_plugin_lowering_host_test.cc"],
    tags = ["manual"],
    deps = [
        ":lut_moe_plugin_op",
        ":lut_moe_plugin_test_graph",
        ":windowed_moe_op",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "lut_moe_plugin_graph_test",
    srcs = ["lut_moe_plugin_graph_test.cc"],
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
        ":lut_moe_plugin",
        ":lut_moe_plugin_fields",
        ":lut_moe_plugin_op",
        ":lut_moe_plugin_test_graph",
        ":tensorrt_graph_builder",
        ":windowed_moe_op",
        ":windowed_router_anchor",
        "//litert/vendors/nvidia/trtllm:moe_cache_gpu_test_util",
        "//litert/vendors/nvidia/trtllm:moe_cache_kernels",
        "//litert/vendors/nvidia/trtllm:moe_cache_layout",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)
# END SMOE LANE 2

# BEGIN impl-1
# What the plugin of odml.gdp3_block decides on the host: its fields, its
# types and the launch it resolves from its tensors. Header only, so its host
# test links neither TensorRT nor a CUDA archive.
cc_library(
    name = "gdp3_plugin_headers",
    hdrs = [
        "gdp3_plugin.h",
        "plugin_fields.h",
    ],
    deps = [
        "//litert/vendors/nvidia/trtllm:gdp3_wide_residual_headers",
        "@local_cuda//:cuda_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "gdp3_plugin",
    srcs = ["gdp3_plugin.cc"],
    hdrs = ["gdp3_plugin.h"],
    tags = ["manual"],
    deps = [
        ":gdp3_plugin_headers",
        "//litert/vendors/nvidia/trtllm:gdp3_wide_residual_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "gdp3_plugin_host_test",
    srcs = ["gdp3_plugin_host_test.cc"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gdp3_plugin_headers",
        ":wide_residual_plugin_headers",
        "//litert/vendors/nvidia/trtllm:gdp3_wide_residual_headers",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "gdp3_plugin_test",
    srcs = ["gdp3_plugin_test.cc"],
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
        ":gdp3_plugin",
        ":gdp3_plugin_headers",
        ":subbyte_gemv_plugin",
        "//litert/vendors/nvidia/trtllm:gdp3_reference",
        "//litert/vendors/nvidia/trtllm:gdp3_wide_residual_kernels",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# What the plugins of odml.wide_residual_read and odml.wide_residual_write
# decide on the host. Header only; gdp3_plugin_host_test covers it.
cc_library(
    name = "wide_residual_plugin_headers",
    hdrs = [
        "plugin_fields.h",
        "wide_residual_plugin.h",
    ],
    deps = [
        "//litert/vendors/nvidia/trtllm:gdp3_wide_residual_headers",
        "@local_cuda//:cuda_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "wide_residual_plugin",
    srcs = ["wide_residual_plugin.cc"],
    hdrs = ["wide_residual_plugin.h"],
    tags = ["manual"],
    deps = [
        ":wide_residual_plugin_headers",
        "//litert/vendors/nvidia/trtllm:gdp3_wide_residual_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

# The wide residual plugins and the layers of odml.clamped_relu_square in
# single-layer engines.
cc_test(
    name = "wide_residual_plugin_test",
    srcs = ["wide_residual_plugin_test.cc"],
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
        ":subbyte_gemv_plugin",
        ":wide_residual_plugin",
        ":wide_residual_plugin_headers",
        "//litert/vendors/nvidia/trtllm:clamped_relu_square",
        "//litert/vendors/nvidia/trtllm:gdp3_wide_residual_kernels",
        "//litert/vendors/nvidia/trtllm:wide_residual_reference",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)
# END impl-1

# BEGIN impl-2
cc_library(
    name = "dsa_plugin_headers",
    hdrs = [
        "dsa_plugin.h",
        "plugin_fields.h",
    ],
    tags = ["manual"],
    deps = [
        "//litert/vendors/nvidia/trtllm:dsa_headers",
        "@local_cuda//:cuda_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "dsa_plugin",
    srcs = ["dsa_plugin.cc"],
    hdrs = ["dsa_plugin.h"],
    tags = ["manual"],
    deps = [
        ":dsa_plugin_headers",
        "//litert/vendors/nvidia/trtllm:dsa_kernels",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "dsa_plugin_host_test",
    srcs = ["dsa_plugin_host_test.cc"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:linux_aarch64": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":dsa_plugin_headers",
        "//litert/vendors/nvidia/trtllm:dsa_headers",
        "@com_google_googletest//:gtest_main",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "dsa_plugin_test",
    srcs = ["dsa_plugin_test.cc"],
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
        ":dsa_plugin",
        ":subbyte_gemv_plugin",
        "//litert/vendors/nvidia/trtllm:dsa_kernels",
        "//litert/vendors/nvidia/trtllm:dsa_reference",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)
# END impl-2

cc_library(
    name = "mamba2_plugin_fields",
    hdrs = ["mamba2_plugin_fields.h"],
    deps = ["//litert/vendors/nvidia/trtllm:mamba2_block_params"],
)

cc_test(
    name = "mamba2_plugin_host_test",
    srcs = ["mamba2_plugin_host_test.cc"],
    deps = [
        ":mamba2_plugin_fields",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "mamba2_plugin",
    srcs = ["mamba2_plugin.cc"],
    hdrs = ["mamba2_plugin.h"],
    tags = ["manual"],
    deps = [
        ":mamba2_plugin_fields",
        "//litert/vendors/nvidia/trtllm:mamba2_block",
        "//litert/vendors/nvidia/trtllm:mamba2_block_params",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "mamba2_plugin_test",
    srcs = ["mamba2_plugin_test.cc"],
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
        ":mamba2_plugin",
        ":subbyte_gemv_plugin",  # TensorRT-RTX addPluginV3 compatibility header.
        "//litert/vendors/nvidia/trtllm:mamba2_block_params",
        "//litert/vendors/nvidia/trtllm:mamba2_reference",
        "//litert/vendors/nvidia/trtllm:slot_test_util",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_library(
    name = "mamba2_match",
    hdrs = ["mamba2_match.h"],
    deps = [
        ":mamba2_plugin_fields",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc:litert_element_type",
        "//litert/cc/internal:litert_tfl_types",
        "//litert/compiler/cc:litert_model",
        "//litert/vendors/nvidia/trtllm:mamba2_block_params",
    ],
)

# Embed the tiny exported mixers in both the host and standalone GPU tests.
cc_library(
    name = "mamba2_testdata",
    testonly = True,
    hdrs = ["mamba2_testdata.h"],
    textual_hdrs = glob(["mamba2_testdata/*.inc"]),
    deps = [
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/core/model:model_load",
        "@com_google_absl//absl/strings",
    ],
)

cc_test(
    name = "mamba2_match_host_test",
    srcs = ["mamba2_match_host_test.cc"],
    # Hashes the embedded files with OpenSSL, which the open source build does
    # not have.
    tags = ["no_oss"],
    deps = [
        ":mamba2_match",
        ":mamba2_testdata",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia/trtllm:mamba2_block_params",
        "//litert/vendors/nvidia/trtllm:mamba2_reference",
        "//third_party/openssl:crypto",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

# The host harness compiles the same lowering fragments as the device test,
# but must not link the static TensorRT plugin registration objects.
[
    cc_library(
        name = "mamba2_lowering" + suffix,
        testonly = bool(suffix),
        hdrs = ["mamba2_lowering.h"] + headers,
        tags = ["manual"],
        textual_hdrs = [
            "mamba2_lowering.inc",
            "nemotron_lowering.inc",
        ],
        deps = [
            ":mamba2_match",
            "//litert/c:litert_common",
            "//litert/c:litert_model_types",
            "//litert/c:litert_op_code",
            "//litert/cc:litert_element_type",
            "//litert/cc:litert_expected",
            "//litert/cc:litert_macros",
            "//litert/compiler/cc:litert_model",
            "//litert/compiler/cc:litert_op_options",
            "//litert/vendors/nvidia/trtllm:mamba2_block_params",
            "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        ] + extra_deps,
    )
    for suffix, headers, extra_deps in [
        (
            "",
            [],
            [
                ":mamba2_plugin",
                ":subbyte_gemv_plugin",
            ],
        ),
        (
            "_host",
            [
                "mamba2_plugin.h",
                "tensorrt_rtx_plugin_compat.h",
            ],
            [],
        ),
    ]
]

[
    cc_test(
        name = "nemotron_graph" + suffix + "_test",
        srcs = ["nemotron_graph_test.cc"],
        local_defines = ["NEMOTRON_GRAPH_HOST_ONLY=1"] if suffix else [],
        tags = [] if suffix else [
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
            ":mamba2_lowering" + suffix,
            ":mamba2_match",
            ":mamba2_testdata",
            "//litert/c:litert_common",
            "//litert/c:litert_model_types",
            "//litert/c:litert_op_code",
            "//litert/c/internal:litert_compiler_context",
            "//litert/cc:litert_buffer_ref",
            "//litert/cc:litert_element_type",
            "//litert/cc:litert_expected",
            "//litert/cc:litert_macros",
            "//litert/compiler/cc:litert_model",
            "//litert/compiler/cc:litert_op_options",
            "//litert/core/model",
            "//litert/vendors/nvidia/trtllm:mamba2_block_params",
            "//tflite/schema:schema_fbs",
            "@com_google_absl//absl/types:span",
            "@com_google_googletest//:gtest_main",
            "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        ] + ([] if suffix else [
            ":mamba2_plugin",
            "@com_google_absl//absl/flags:flag",
            "@local_cuda//:cuda_headers",
            "@local_cuda//:cuda_runtime",
            "@local_tensorrt_rtx//:tensorrt_rtx_stub",
            "//litert/vendors/nvidia/trtllm:mamba2_reference",
            "//litert/vendors/nvidia/trtllm:slot_test_util",
        ]),
    )
    for suffix in [
        "",
        "_host",
    ]
]
