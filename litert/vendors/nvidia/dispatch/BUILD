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
load("//litert/build_common:litert_build_defs.bzl", "litert_dispatch_api")
load("//third_party/nvidia_cuda:build_defs.bzl", "cuda_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//litert:__subpackages__"],
)

cc_library(
    name = "greedy_sampler_c_api",
    hdrs = ["greedy_sampler_c_api.h"],
    visibility = ["//visibility:public"],
    deps = ["//litert/c:litert_common"],
)

cc_library(
    name = "topk_candidates_c_api",
    hdrs = ["topk_candidates_c_api.h"],
    visibility = ["//visibility:public"],
    deps = ["//litert/c:litert_common"],
)

cc_library(
    name = "tensor_buffer_copy_c_api",
    hdrs = ["tensor_buffer_copy_c_api.h"],
    visibility = ["//visibility:public"],
    deps = ["//litert/c:litert_common"],
)

cc_library(
    name = "deferred_run_c_api",
    hdrs = ["deferred_run_c_api.h"],
    visibility = ["//visibility:public"],
    deps = ["//litert/c:litert_common"],
)

cc_library(
    name = "token_table_c_api",
    hdrs = ["token_table_c_api.h"],
    visibility = ["//visibility:public"],
    deps = ["//litert/c:litert_common"],
)

cc_library(
    name = "step_sampler_c_api",
    hdrs = ["step_sampler_c_api.h"],
    visibility = ["//visibility:public"],
    deps = ["//litert/c:litert_common"],
)

cc_library(
    name = "decode_slots_c_api",
    hdrs = ["decode_slots_c_api.h"],
    visibility = ["//visibility:public"],
    deps = ["//litert/c:litert_common"],
)

cc_library(
    name = "dispatch_profiler",
    srcs = ["dispatch_profiler.cc"],
    hdrs = ["dispatch_profiler.h"],
    tags = ["manual"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "aot_artifact",
    srcs = ["aot_artifact.cc"],
    hdrs = ["aot_artifact.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:windows_compat",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/synchronization",
    ],
)

# Pure-host decision policy for whole-graph CUDA capture failure fallback.
cc_library(
    name = "capture_fallback",
    hdrs = ["capture_fallback.h"],
)

cc_library(
    name = "runtime_cache",
    srcs = ["runtime_cache.cc"],
    hdrs = ["runtime_cache.h"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/vendors/nvidia:windows_compat",
        "@local_cuda//:cuda_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "weight_store",
    srcs = ["weight_store.cc"],
    hdrs = ["weight_store.h"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:cuda_vmm",
        "//litert/vendors/nvidia:tensorrt_features",
        "//litert/vendors/nvidia:upload_buffer",
        "//litert/vendors/nvidia:windows_compat",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_test(
    name = "weight_store_test",
    srcs = ["weight_store_test.cc"],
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
        ":dispatch_api",
        ":weight_store",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c/internal:litert_compiler_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/model",
        "//litert/vendors/c:litert_compiler_plugin",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:cuda_vmm",
        "//litert/vendors/nvidia:upload_buffer",
        "//litert/vendors/nvidia/compiler:compiler_plugin",
        "//litert/vendors/nvidia/compiler:weight_holder_calibration",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "runtime_cache_test",
    srcs = ["runtime_cache_test.cc"],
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
        ":runtime_cache",
        "//litert/c:litert_common",
        "//litert/vendors/nvidia:windows_compat",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "aot_artifact_test",
    srcs = ["aot_artifact_test.cc"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":aot_artifact",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:windows_compat",
        "@com_google_googletest//:gtest_main",
    ],
)

cuda_library(
    name = "greedy_sampler_kernel_cuda",
    srcs = ["greedy_sampler_kernel.cu"],
    hdrs = ["greedy_sampler_kernel.h"],
    linkstatic = 1,
    tags = ["manual"],
    deps = ["@local_cuda//:cuda_runtime"],
)

cc_import(
    name = "greedy_sampler_kernel_archive",
    static_library = ":greedy_sampler_kernel_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "greedy_sampler_kernel",
    hdrs = ["greedy_sampler_kernel.h"],
    tags = ["manual"],
    deps = [
        ":greedy_sampler_kernel_archive",
        "@local_cuda//:cuda_headers",
    ],
)

cuda_library(
    name = "step_feed_kernel_cuda",
    srcs = ["step_feed_kernel.cu"],
    hdrs = ["step_feed_kernel.h"],
    linkstatic = 1,
    tags = ["manual"],
    deps = ["@local_cuda//:cuda_runtime"],
)

cc_import(
    name = "step_feed_kernel_archive",
    static_library = ":step_feed_kernel_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "step_feed_kernel",
    hdrs = ["step_feed_kernel.h"],
    tags = ["manual"],
    deps = [
        ":step_feed_kernel_archive",
        "@local_cuda//:cuda_headers",
    ],
)

cuda_library(
    name = "mask_fill_kernel_cuda",
    srcs = ["mask_fill_kernel.cu"],
    hdrs = ["mask_fill_kernel.h"],
    linkstatic = 1,
    tags = ["manual"],
    deps = ["@local_cuda//:cuda_runtime"],
)

cc_import(
    name = "mask_fill_kernel_archive",
    static_library = ":mask_fill_kernel_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "mask_fill_kernel",
    hdrs = ["mask_fill_kernel.h"],
    tags = ["manual"],
    deps = [
        ":mask_fill_kernel_archive",
        "@local_cuda//:cuda_headers",
    ],
)

cuda_library(
    name = "step_sample_kernel_cuda",
    srcs = ["step_sample_kernel.cu"],
    hdrs = ["step_sample_kernel.h"],
    linkstatic = 1,
    tags = ["manual"],
    deps = ["@local_cuda//:cuda_runtime"],
)

cc_import(
    name = "step_sample_kernel_archive",
    static_library = ":step_sample_kernel_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "step_sample_kernel",
    hdrs = ["step_sample_kernel.h"],
    tags = ["manual"],
    deps = [
        ":step_sample_kernel_archive",
        "@local_cuda//:cuda_headers",
    ],
)

cuda_library(
    name = "topk_candidates_kernel_cuda",
    srcs = ["topk_candidates_kernel.cu"],
    hdrs = ["topk_candidates_kernel.h"],
    linkstatic = 1,
    tags = ["manual"],
    deps = ["@local_cuda//:cuda_runtime"],
)

cc_import(
    name = "topk_candidates_kernel_archive",
    static_library = ":topk_candidates_kernel_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "topk_candidates_kernel",
    hdrs = ["topk_candidates_kernel.h"],
    tags = ["manual"],
    deps = [
        ":topk_candidates_kernel_archive",
        "@local_cuda//:cuda_headers",
    ],
)

cuda_library(
    name = "zero_copy_scatter_kernel_cuda",
    srcs = ["zero_copy_scatter_kernel.cu"],
    hdrs = ["zero_copy_scatter_kernel.h"],
    linkstatic = 1,
    tags = ["manual"],
    deps = ["@local_cuda//:cuda_runtime"],
)

cc_import(
    name = "zero_copy_scatter_kernel_archive",
    static_library = ":zero_copy_scatter_kernel_cuda",
    tags = ["manual"],
    alwayslink = 1,
)

cc_library(
    name = "zero_copy_scatter_kernel",
    hdrs = ["zero_copy_scatter_kernel.h"],
    tags = ["manual"],
    deps = [
        ":zero_copy_scatter_kernel_archive",
        "@local_cuda//:cuda_headers",
    ],
)

litert_dispatch_api(
    name = "dispatch_api",
    srcs = ["dispatch_api.cc"],
    hdrs = [
        "cuda_buffer_host_cache.h",
        "decode_slot_bindings.h",
        "draft_chain.h",
        "dump_outputs_spec.h",
        "fused_topk_registry.h",
        "in_place_state.h",
        "logits_snapshot.h",
        "pending_copies.h",
        "pending_copies_cuda.h",
        "pending_runs.h",
        "tensor_buffer_copy.h",
        "tensor_buffer_layout.h",
        "tensor_buffer_view.h",
        "zero_copy_upload.h",
        "//litert/vendors/c:litert_dispatch.h",
    ],
    export_litert_only = True,
    linkopts = select({
        "//litert:windows": [],
        "//conditions:default": [
            "-Wl,-soname=libLiteRtDispatch_Nvidia.so",
            "-Wl,--no-warn-backrefs",
            "-Wl,-rpath,$$ORIGIN",
            "-Wl,-rpath,/usr/lib/x86_64-linux-gnu",
        ],
    }),
    local_defines = select({
        "//litert:windows": ["LITERT_COMPILE_LIBRARY"],
        "//conditions:default": [],
    }),
    shared_lib_name = "dispatch_api_so",
    so_name = "libLiteRtDispatch_Nvidia.so",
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
        ":aot_artifact",
        ":capture_fallback",
        ":decode_slots_c_api",
        ":deferred_run_c_api",
        ":dispatch_profiler",
        ":greedy_sampler_c_api",
        ":greedy_sampler_kernel",
        ":mask_fill_kernel",
        ":moe_stream_budget",
        ":moe_stream_cache",
        ":moe_stream_options",
        ":moe_stream_session_cuda",
        ":runtime_cache",
        ":step_feed_kernel",
        ":step_sample_kernel",
        ":step_sampler_c_api",
        ":tensor_buffer_copy_c_api",
        ":token_table_c_api",
        ":topk_candidates_c_api",
        ":topk_candidates_kernel",
        ":weight_store",
        ":zero_copy_scatter_kernel",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_header",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_event_header",
        "//litert/c:litert_layout",
        "//litert/c:litert_metrics",
        "//litert/c:litert_model_types",
        "//litert/c:litert_options_header",
        "//litert/c:litert_profiler_types",
        "//litert/c:litert_tensor_buffer_header",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_runtime_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:memory_profile",
        "//litert/vendors/nvidia:tensorrt_logger",
        "//litert/vendors/nvidia:tensorrt_runtime",
        "//litert/vendors/nvidia:upload_buffer",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/compiler:argmax_plugin",
        "//litert/vendors/nvidia/compiler:cache_update_plugin",
        "//litert/vendors/nvidia/compiler:decode_attention_plugin",
        "//litert/vendors/nvidia/compiler:dsa_plugin",
        "//litert/vendors/nvidia/compiler:gated_delta_plugin",
        "//litert/vendors/nvidia/compiler:gdp3_plugin",
        "//litert/vendors/nvidia/compiler:hyper_connection_plugin",
        "//litert/vendors/nvidia/compiler:int8_cache_write_plugin",
        "//litert/vendors/nvidia/compiler:lut_linear_plugin",
        "//litert/vendors/nvidia/compiler:lut_moe_plugin",
        "//litert/vendors/nvidia/compiler:lut_moe_plugin_fields",
        "//litert/vendors/nvidia/compiler:mamba2_plugin",
        "//litert/vendors/nvidia/compiler:moe_plugin",
        "//litert/vendors/nvidia/compiler:ple_tail_plugin",
        "//litert/vendors/nvidia/compiler:qkv_norm_rope_plugin",
        "//litert/vendors/nvidia/compiler:qsa_attention_plugin",
        "//litert/vendors/nvidia/compiler:quant_attention_plugin",
        "//litert/vendors/nvidia/compiler:quant_linear_plugin",
        "//litert/vendors/nvidia/compiler:rotated_linear_gemm_group_plugin",
        "//litert/vendors/nvidia/compiler:slot_plugins",
        "//litert/vendors/nvidia/compiler:subbyte_gemv_plugin",
        "//litert/vendors/nvidia/compiler:wide_residual_plugin",
        "//litert/vendors/nvidia/compiler:windowed_moe_plugin",
        "//litert/vendors/nvidia/experimental/megakernel:megakernel_plugin",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "//litert/vendors/nvidia/trtllm:lut_kernels",
        "//litert/vendors/nvidia/trtllm:moe_cache_kernels",
        "//litert/vendors/nvidia/trtllm:moe_cache_layout",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
        "//third_party/odml/litert/weight_loader/streaming:async_expert_bank_reader",
        "//third_party/odml/litert/weight_loader/streaming:lut_moe_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:stream_metrics",
        "//third_party/odml/litert/weight_loader/streaming:stream_packing",
        "@com_google_absl//absl/numeric:int128",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# Whole-graph CUDA capture failure fallback policy: needs no GPU.
cc_test(
    name = "capture_fallback_test",
    srcs = ["capture_fallback_test.cc"],
    deps = [
        ":capture_fallback",
        "@com_google_googletest//:gtest_main",
    ],
)

# Which outputs a step leaves in an input's buffer: needs no GPU.
cc_test(
    name = "in_place_state_test",
    srcs = [
        "in_place_state.h",
        "in_place_state_test.cc",
    ],
    deps = [
        "//litert/vendors/nvidia:cache_layout",
        "@com_google_googletest//:gtest_main",
    ],
)

# Which buffers can be a decode slot, what the slots are bound to and which
# slots a step may name (decode_slots_c_api.h): needs no GPU.
cc_test(
    name = "decode_slot_bindings_test",
    srcs = [
        "cuda_buffer_host_cache.h",
        "decode_slot_bindings.h",
        "decode_slot_bindings_test.cc",
        "in_place_state.h",
    ],
    deps = [
        "//litert/c:litert_common",
        "@com_google_googletest//:gtest_main",
    ],
)

# Multi-row top-k fusion registry state machine: needs no GPU.
cc_test(
    name = "fused_topk_registry_test",
    srcs = [
        "fused_topk_registry.h",
        "fused_topk_registry_test.cc",
    ],
    deps = [
        "@com_google_googletest//:gtest_main",
    ],
)

# Device logits snapshot buffer-coherence state machine: needs no GPU.
cc_test(
    name = "logits_snapshot_test",
    srcs = [
        "logits_snapshot.h",
        "logits_snapshot_test.cc",
    ],
    deps = [
        "@com_google_googletest//:gtest_main",
    ],
)

# Round-deep MTP draft chain bookkeeping state machine: needs no GPU.
cc_test(
    name = "draft_chain_test",
    srcs = [
        "draft_chain.h",
        "draft_chain_test.cc",
    ],
    deps = [
        "@com_google_googletest//:gtest_main",
    ],
)

# LITERT_NVIDIA_DISPATCH_DUMP_OUTPUTS spec parser: needs no GPU.
cc_test(
    name = "dump_outputs_spec_test",
    srcs = [
        "dump_outputs_spec.h",
        "dump_outputs_spec_test.cc",
    ],
    deps = [
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "tensor_buffer_layout_test",
    srcs = [
        "tensor_buffer_layout.h",
        "tensor_buffer_layout_test.cc",
    ],
    deps = [
        "//litert/c:litert_layout",
        "//litert/vendors/nvidia:cache_layout",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "cuda_buffer_host_cache_test",
    srcs = [
        "cuda_buffer_host_cache.h",
        "cuda_buffer_host_cache_test.cc",
        "logits_snapshot.h",
    ],
    deps = [
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "tensor_buffer_view_test",
    srcs = [
        "tensor_buffer_view.h",
        "tensor_buffer_view_test.cc",
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "@com_google_googletest//:gtest_main",
    ],
)

# Bookkeeping of the device copies nobody has waited for yet: needs no GPU.
cc_test(
    name = "pending_copies_test",
    srcs = [
        "pending_copies.h",
        "pending_copies_test.cc",
    ],
    deps = [
        "@com_google_googletest//:gtest_main",
    ],
)

# The same bookkeeping with the CUDA calls of the dispatch library. Links no
# TensorRT, so it runs on a remote GPU: bazel test --config=cuda.
cc_test(
    name = "pending_copies_gpu_test",
    srcs = [
        "pending_copies.h",
        "pending_copies_cuda.h",
        "pending_copies_gpu_test.cc",
    ],
    tags = [
        "manual",
        "requires-gpu-sm90",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# Bookkeeping of the runs nobody has waited for yet: needs no GPU.
cc_test(
    name = "pending_runs_test",
    srcs = [
        "pending_runs.h",
        "pending_runs_test.cc",
    ],
    deps = [
        "@com_google_googletest//:gtest_main",
    ],
)

# The same bookkeeping around work queued on a CUDA stream. Links no TensorRT,
# so it runs on a remote GPU: bazel test --config=cuda.
cc_test(
    name = "pending_runs_gpu_test",
    srcs = [
        "pending_runs.h",
        "pending_runs_gpu_test.cc",
    ],
    tags = [
        "manual",
        "requires-gpu-sm90",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# Pure-host validation and batch planning for LiteRtDispatchNvidiaCopyTensorBuffers.
cc_test(
    name = "tensor_buffer_copy_test",
    srcs = [
        "tensor_buffer_copy.h",
        "tensor_buffer_copy_test.cc",
        "tensor_buffer_layout.h",
        "tensor_buffer_view.h",
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/cc:litert_expected",
        "//litert/vendors/nvidia:cache_layout",
        "@com_google_googletest//:gtest_main",
    ],
)

# The plan of an invocation's zero-copy uploads: needs no GPU.
cc_test(
    name = "zero_copy_upload_test",
    srcs = [
        "cuda_buffer_host_cache.h",
        "zero_copy_upload.h",
        "zero_copy_upload_test.cc",
    ],
    deps = [
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "quant_cache_dispatch_test",
    srcs = ["quant_cache_dispatch_test.cc"],
    env = {
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS": "1",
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
        ":dispatch_api",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c/internal:litert_compiler_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/compiler/cc:litert_model",
        "//litert/core/util:tensor_type_util",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/compiler:quant_attention_test_graph",
        "//litert/vendors/nvidia/compiler:tensorrt_graph_builder",
        "//litert/vendors/nvidia/trtllm:quant_attention_reference",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# A state that a plugin updates in place, bound in its input's buffer and
# elsewhere.
cc_test(
    name = "in_place_state_dispatch_test",
    srcs = ["in_place_state_dispatch_test.cc"],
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
        ":dispatch_api",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c/internal:litert_compiler_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/core/util:tensor_type_util",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia/compiler:quant_attention_test_graph",
        "//litert/vendors/nvidia/compiler:tensorrt_graph_builder",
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
    name = "bounds_mask_dispatch_test",
    srcs = ["bounds_mask_dispatch_test.cc"],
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
        ":dispatch_api",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c/internal:litert_compiler_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/core/util:tensor_type_util",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/compiler:quant_attention_test_graph",
        "//litert/vendors/nvidia/compiler:tensorrt_graph_builder",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "aot_engine_residency_test",
    srcs = ["aot_engine_residency_test.cc"],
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
        ":dispatch_api",
        ":greedy_sampler_c_api",
        ":token_table_c_api",
        ":topk_candidates_c_api",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:cache_layout",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# For the GPU tests: a driver that refuses page-locked memory when a test says
# so (CudaPageLockCallForTest of upload_buffer.h).
cc_library(
    name = "page_lock_test_answers",
    testonly = True,
    hdrs = ["page_lock_test_answers.h"],
    tags = ["manual"],
    deps = [
        "//litert/vendors/nvidia:upload_buffer",
        "@local_cuda//:cuda_headers",
    ],
)

cc_test(
    name = "zero_copy_upload_dispatch_test",
    srcs = ["zero_copy_upload_dispatch_test.cc"],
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
        ":dispatch_api",
        ":greedy_sampler_c_api",
        ":page_lock_test_answers",
        ":topk_candidates_c_api",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_expected",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:upload_buffer",
        "//litert/vendors/nvidia:windows_compat",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "capture_fallback_dispatch_test",
    srcs = ["capture_fallback_dispatch_test.cc"],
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
        ":dispatch_api",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c/internal:litert_compiler_context",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/model",
        "//litert/core/util:tensor_type_util",
        "//litert/vendors/c:litert_compiler_plugin",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/compiler:compiler_plugin",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "process_arena_dispatch_test",
    srcs = ["process_arena_dispatch_test.cc"],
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
        ":dispatch_api",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c/internal:litert_compiler_context",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/core/util:tensor_type_util",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/compiler:tensorrt_graph_builder",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "greedy_sampler_kernel_test",
    srcs = ["greedy_sampler_kernel_test.cc"],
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
        ":greedy_sampler_kernel",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "step_feed_kernel_test",
    srcs = ["step_feed_kernel_test.cc"],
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
        ":step_feed_kernel",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "mask_fill_kernel_test",
    srcs = ["mask_fill_kernel_test.cc"],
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
        ":mask_fill_kernel",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "step_sample_kernel_test",
    srcs = ["step_sample_kernel_test.cc"],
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
        ":step_sample_kernel",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "token_table_c_api_test",
    srcs = ["token_table_c_api_test.cc"],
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
        ":dispatch_api",
        ":token_table_c_api",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "greedy_sampler_c_api_test",
    srcs = ["greedy_sampler_c_api_test.cc"],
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
        ":dispatch_api",
        ":greedy_sampler_c_api",
        ":page_lock_test_answers",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:upload_buffer",
        "//litert/vendors/nvidia:windows_compat",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "topk_candidates_kernel_test",
    srcs = ["topk_candidates_kernel_test.cc"],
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
        ":topk_candidates_kernel",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "zero_copy_scatter_kernel_test",
    srcs = ["zero_copy_scatter_kernel_test.cc"],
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
        ":zero_copy_scatter_kernel",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "topk_candidates_c_api_test",
    srcs = ["topk_candidates_c_api_test.cc"],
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
        ":dispatch_api",
        ":page_lock_test_answers",
        ":topk_candidates_c_api",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:upload_buffer",
        "//litert/vendors/nvidia:windows_compat",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# The decode slots a runtime steps (decode_slots_c_api.h), on a device: a
# slot's step in the decode engine and in the batched engines of 2 to 4 slots
# against the decode engine's own invocation.
cc_test(
    name = "decode_slots_c_api_test",
    srcs = ["decode_slots_c_api_test.cc"],
    env = {
        "LITERT_NVIDIA_DISPATCH_SLOTS": "4",
    },
    tags = [
        "exclusive",
        "manual",
        "requires-gpu",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":decode_slots_c_api",
        ":dispatch_api",
        ":tensor_buffer_copy_c_api",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_expected",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia/compiler:subbyte_gemv_plugin",
        "//litert/vendors/nvidia/compiler:tensorrt_graph_builder",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

cc_test(
    name = "tensor_buffer_copy_c_api_test",
    srcs = ["tensor_buffer_copy_c_api_test.cc"],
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
        ":dispatch_api",
        ":tensor_buffer_copy_c_api",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_compiler_context",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/core/util:tensor_type_util",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/compiler:quant_attention_test_graph",
        "//litert/vendors/nvidia/compiler:tensorrt_graph_builder",
        "//litert/vendors/nvidia/trtllm:gated_delta_reference",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# The invocations that return before they complete, on the dispatch library
# itself: needs a GPU and the TensorRT-RTX runtime.
cc_test(
    name = "deferred_run_dispatch_test",
    srcs = ["deferred_run_dispatch_test.cc"],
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
        ":deferred_run_c_api",
        ":dispatch_api",
        ":tensor_buffer_copy_c_api",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_compiler_context",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/core/util:tensor_type_util",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:windows_compat",
        "//litert/vendors/nvidia/compiler:quant_attention_test_graph",
        "//litert/vendors/nvidia/compiler:tensorrt_graph_builder",
        "//litert/vendors/nvidia/trtllm:gated_delta_reference",
        "//litert/vendors/nvidia/trtllm:gemma4_head_kernels",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)

# The trace of a streaming MoE session: its events, kept in memory and written
# as Chrome Trace Event JSON (pure host; no CUDA dependency).
cc_library(
    name = "moe_stream_trace",
    srcs = ["moe_stream_trace.cc"],
    hdrs = ["moe_stream_trace.h"],
    deps = [
        "//litert/vendors/nvidia/trtllm:moe_stream_instrumentation",
    ],
)

cc_test(
    name = "moe_stream_trace_test",
    srcs = ["moe_stream_trace_test.cc"],
    deps = [
        ":moe_stream_trace",
        "//litert/vendors/nvidia/trtllm:moe_stream_instrumentation",
        "@com_github_nlohmann_json//:json",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "moe_stream_budget",
    hdrs = ["moe_stream_budget.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/vendors/nvidia/trtllm:moe_cache_layout",
        "@com_google_absl//absl/numeric:int128",
    ],
)

cc_test(
    name = "moe_stream_budget_test",
    srcs = ["moe_stream_budget_test.cc"],
    deps = [
        ":moe_stream_budget",
        "@com_google_googletest//:gtest_main",
    ],
)

# Header-only target for MoeStreamSession so pure-host consumers like
# moe_stream_options do not pull a duplicate non-CUDA moe_stream_session.o
# into CUDA-linked binaries (dispatch_api).
cc_library(
    name = "moe_stream_session_headers",
    hdrs = [
        "moe_stream_cache.h",
        "moe_stream_session.h",
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/vendors/nvidia/trtllm:moe_cache_layout",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:io_executor",
        "//third_party/odml/litert/weight_loader/streaming:lut_moe_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:memory_availability",
        "//third_party/odml/litert/weight_loader/streaming:window_slot_table",
    ],
)

# Host service linked into both backend variants of the session.
cc_library(
    name = "moe_stream_cache",
    srcs = ["moe_stream_cache.cc"],
    hdrs = ["moe_stream_cache.h"],
    deps = [
        ":moe_stream_budget",
        ":moe_stream_session_headers",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/vendors/nvidia/trtllm:lut_linear_formats",
        "//litert/vendors/nvidia/trtllm:moe_cache_class_lru",
        "//litert/vendors/nvidia/trtllm:moe_cache_layout",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "//third_party/odml/litert/weight_loader/streaming:async_expert_bank_reader",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:io_executor",
        "//third_party/odml/litert/weight_loader/streaming:io_uring_expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:lut_moe_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:memory_availability",
        "//third_party/odml/litert/weight_loader/streaming:overlapped_expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:pinned_io_ring",
    ],
)

cc_library(
    name = "moe_stream_cache_test_device",
    testonly = 1,
    hdrs = ["moe_stream_cache_test_device.h"],
    deps = [
        "//litert/vendors/nvidia/trtllm:lut_linear_formats",
        "//litert/vendors/nvidia/trtllm:lut_moe_reference",
        "//litert/vendors/nvidia/trtllm:moe_cache_class_lru",
        "//litert/vendors/nvidia/trtllm:moe_cache_layout",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
    ],
)

cc_test(
    name = "moe_stream_cache_test",
    srcs = ["moe_stream_cache_test.cc"],
    deps = [
        ":moe_stream_cache",
        ":moe_stream_cache_test_device",
        ":moe_stream_session",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/vendors/nvidia/trtllm:lut_linear_formats",
        "//litert/vendors/nvidia/trtllm:lut_moe_reference",
        "//litert/vendors/nvidia/trtllm:moe_cache_class_lru",
        "//litert/vendors/nvidia/trtllm:moe_cache_layout",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "//third_party/odml/litert/weight_loader/streaming:direct_io_probe",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:fake_expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:io_executor",
        "//third_party/odml/litert/weight_loader/streaming:lut_moe_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:memory_availability",
        "//third_party/odml/litert/weight_loader/streaming:synthetic_expert_bank",
        "@com_google_googletest//:gtest_main",
    ],
)

# Model-scoped streaming MoE session (pure host build with injectable device
# backend; no CUDA dependency).
cc_library(
    name = "moe_stream_session",
    srcs = ["moe_stream_session.cc"],
    hdrs = ["moe_stream_session.h"],
    deps = [
        ":moe_stream_cache",
        ":moe_stream_trace",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/vendors/nvidia/compiler:moe_ext_encoding",
        "//litert/vendors/nvidia/trtllm:moe_cache_layout",
        "//litert/vendors/nvidia/trtllm:moe_stream_instrumentation",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "//third_party/odml/litert/weight_loader/streaming:async_expert_bank_reader",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:io_executor",
        "//third_party/odml/litert/weight_loader/streaming:io_uring_expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:lut_moe_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:memory_availability",
        "//third_party/odml/litert/weight_loader/streaming:window_slot_table",
    ],
)

# Model-scoped streaming MoE session with CUDA device backend enabled.
cc_library(
    name = "moe_stream_session_cuda",
    srcs = ["moe_stream_session.cc"],
    hdrs = ["moe_stream_session.h"],
    linkopts = select({
        "//litert:windows": [],
        "//conditions:default": ["-ldl"],
    }),
    local_defines = ["LITERT_NVIDIA_MOE_STREAM_HAS_CUDA=1"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":moe_stream_cache",
        ":moe_stream_trace",
        "@com_google_absl//absl/base:core_headers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        # copybara:uncomment "//third_party/gpus/cuda:nvtx_headers",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/vendors/nvidia/compiler:moe_ext_encoding",
        "//litert/vendors/nvidia/trtllm:lut_kernels",
        "//litert/vendors/nvidia/trtllm:moe_cache_kernels",
        "//litert/vendors/nvidia/trtllm:moe_cache_layout",
        "//litert/vendors/nvidia/trtllm:moe_stream_instrumentation",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "//third_party/odml/litert/weight_loader/streaming:async_expert_bank_reader",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:io_executor",
        "//third_party/odml/litert/weight_loader/streaming:io_uring_expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:lut_moe_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:memory_availability",
        "//third_party/odml/litert/weight_loader/streaming:window_slot_table",
    ],
)

cc_test(
    name = "moe_stream_session_test",
    srcs = ["moe_stream_session_test.cc"],
    deps = [
        ":moe_stream_session",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/vendors/nvidia/trtllm:moe_stream_instrumentation",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "//third_party/odml/litert/weight_loader/streaming:async_expert_bank_reader",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:fake_expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:io_executor",
        "//third_party/odml/litert/weight_loader/streaming:io_uring_expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:synthetic_expert_bank",
        "//third_party/odml/litert/weight_loader/streaming:windowed_op_schema",
        "//third_party/odml/litert/weight_loader/streaming:windowed_router",
        "@com_github_nlohmann_json//:json",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "moe_stream_session_gpu_test",
    srcs = ["moe_stream_session_gpu_test.cc"],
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
        ":moe_stream_budget",
        ":moe_stream_cache",
        ":moe_stream_session_cuda",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/vendors/nvidia/trtllm:lut_kernels",
        "//litert/vendors/nvidia/trtllm:lut_linear_formats",
        "//litert/vendors/nvidia/trtllm:moe_cache_class_lru",
        "//litert/vendors/nvidia/trtllm:moe_cache_kernels",
        "//litert/vendors/nvidia/trtllm:moe_cache_layout",
        "//litert/vendors/nvidia/trtllm:moe_stream_instrumentation",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "//third_party/odml/litert/weight_loader/streaming:direct_io_probe",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:fake_expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:io_executor",
        "//third_party/odml/litert/weight_loader/streaming:lut_moe_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:memory_availability",
        "//third_party/odml/litert/weight_loader/streaming:synthetic_expert_bank",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

# Pure-host parsing of LrtWeightStreamingOptions, LiteRtWeightStreamSources,
# and §6.9 debug environment overrides (zero CUDA/TensorRT dependencies).
cc_library(
    name = "moe_stream_options",
    srcs = ["moe_stream_options.cc"],
    hdrs = ["moe_stream_options.h"],
    deps = [
        ":moe_stream_session_headers",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_weight_stream_sources",
        "//litert/c/options:litert_weight_streaming_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/vendors/nvidia/trtllm:moe_cache_layout",
        "//litert/vendors/nvidia/trtllm:moe_stream_instrumentation",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:stream_packing",
    ],
)

cc_test(
    name = "moe_stream_options_test",
    srcs = ["moe_stream_options_test.cc"],
    env = {
        "LITERT_NVIDIA_MOE_STREAM_WATCHDOG_MS": "3456",
    },
    deps = [
        ":moe_stream_options",
        ":moe_stream_session",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c:litert_opaque_options",
        "//litert/c:litert_options",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_compiler_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_weight_stream_sources",
        "//litert/c/options:litert_weight_streaming_options",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/vendors/nvidia/compiler:windowed_moe_op",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
        "//tflite/schema:schema_fbs",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:fake_expert_record_source",
        "//third_party/odml/litert/weight_loader/streaming:io_executor",
        "//third_party/odml/litert/weight_loader/streaming:stream_packing",
        "//third_party/odml/litert/weight_loader/streaming:synthetic_expert_bank",
        "//third_party/odml/litert/weight_loader/streaming:windowed_op_schema",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "moe_stream_dispatch_test",
    srcs = ["moe_stream_dispatch_test.cc"],
    data = [
        ":dispatch_api_so",
        "//litert/vendors/nvidia/compiler:compiler_plugin_so",
    ],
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
        ":dispatch_api",
        ":moe_stream_budget",
        ":moe_stream_cache",
        ":moe_stream_options",
        ":moe_stream_session_cuda",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_compiled_model",
        "//litert/c:litert_metrics",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c:litert_opaque_options",
        "//litert/c:litert_options",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_compiler_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_weight_stream_sources",
        "//litert/c/options:litert_weight_streaming_options",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/options:litert_weight_streaming_options",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/core/util:tensor_type_util",
        "//litert/test:common",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/nvidia:bytecode",
        "//litert/vendors/nvidia/compiler:tensorrt_graph_builder",
        "//litert/vendors/nvidia/compiler:windowed_moe_op",
        "//litert/vendors/nvidia/trtllm:lut_kernels",
        "//litert/vendors/nvidia/trtllm:lut_linear_formats",
        "//litert/vendors/nvidia/trtllm:moe_cache_class_lru",
        "//litert/vendors/nvidia/trtllm:moe_cache_kernels",
        "//litert/vendors/nvidia/trtllm:moe_cache_layout",
        "//litert/vendors/nvidia/trtllm:moe_stream_instrumentation",
        "//litert/vendors/nvidia/trtllm:moe_stream_mailbox",
        "//tflite/schema:schema_fbs",
        "//third_party/odml/litert/weight_loader/streaming:direct_io_probe",
        "//third_party/odml/litert/weight_loader/streaming:expert_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:lut_moe_record_layout",
        "//third_party/odml/litert/weight_loader/streaming:lut_op_schema",
        "//third_party/odml/litert/weight_loader/streaming:stream_metrics",
        "//third_party/odml/litert/weight_loader/streaming:stream_packing",
        "//third_party/odml/litert/weight_loader/streaming:synthetic_expert_bank",
        "//third_party/odml/litert/weight_loader/streaming:windowed_moe_reference",
        "//third_party/odml/litert/weight_loader/streaming:windowed_op_schema",
        "//third_party/odml/litert/weight_loader/streaming:windowed_router",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//:runtime_cc",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
        "@local_tensorrt_rtx//:tensorrt_rtx_stub",
    ],
)
