# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Qwen3.5 text decoder on the LiteRT Tensor API. See README.md for the
# architecture card, the current gap list and the bring-up status.

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
# copybara:uncomment load("@build_bazel_rules_apple//apple:ios.bzl", "ios_unit_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

exports_files([
    "testdata/qwen3_5_0_8b_config.json",
    "testdata/qwen3_5_0_8b_gguf_q4_0_text_goldens.json",
    "testdata/real_size_hybrid_logits.txt",
])

cc_library(
    name = "qwen3_5_config",
    srcs = ["qwen3_5_config.cc"],
    hdrs = ["qwen3_5_config.h"],
    deps = [
        "//tensor/models/common:hf_config",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "qwen3_5_config_test",
    srcs = ["qwen3_5_config_test.cc"],
    data = [
        "testdata/qwen3_5_0_8b_config.json",
        "testdata/qwen3_5_27b_config.json",
    ],
    deps = [
        ":qwen3_5_config",
        "//tensor/models/common/testing:test_file_util",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "qwen3_5_weights",
    srcs = ["qwen3_5_weights.cc"],
    hdrs = ["qwen3_5_weights.h"],
    deps = [
        ":qwen3_5_config",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:type_id",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:weight_map",
        "//tensor/utils:macros",
        "//tensor/utils:parallel",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "qwen3_5_ops_graph",
    hdrs = ["qwen3_5_ops_graph.h"],
    deps = [
        "//tensor/internal:graph",
        "//tensor/models/common:transformer_ops_graph",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "qwen3_5_ops",
    hdrs = ["qwen3_5_ops.h"],
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_ops_graph",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/examples/ops/transformer:transformer_ops",
        "//tensor/internal:arithmetic_helpers",
        "//tensor/internal:graph",
        "//tensor/models/common:transformer_blocks",
        "@com_google_absl//absl/types:source_location",
    ],
)

cc_library(
    name = "qwen3_5_ops_ml_drift",
    srcs = ["qwen3_5_ops_ml_drift.cc"],
    hdrs = ["qwen3_5_ops_ml_drift.h"],
    deps = [
        ":qwen3_5_ops_graph",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/examples/ops/transformer:transformer_ops_ml_drift",
        "//tensor/internal:graph",
        "//tensor/internal:mixin",
        "//tensor/models/common:transformer_ops_ml_drift",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

# copybara:uncomment_begin(google-only)
# cc_library(
#     name = "qwen3_5_ops_execution_plan",
#     srcs = ["qwen3_5_ops_execution_plan.cc"],
#     hdrs = ["qwen3_5_ops_execution_plan.h"],
#     deps = [
#         ":qwen3_5_ops_graph",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:statusor",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/strings:string_view",
#         "@com_google_absl//absl/types:span",
#         "//tensor",
#         "//tensor:arithmetic_graph",
#         "//tensor/backends/execution_plan:arithmetic_execution_plan",
#         "//tensor/backends/execution_plan:execution_plan_conversion",
#         "//tensor/examples/ops/transformer:transformer_ops_execution_plan",
#         "//tensor/examples/ops/transformer:transformer_ops_graph",
#         "//tensor/internal:graph",
#         "//tensor/internal:mixin",
#         "//tensor/models/common:execution_plan_utils",
#         "//tensor/utils:macros",
#     ],
# )
# copybara:uncomment_end

cc_library(
    name = "qwen3_5_graph",
    hdrs = ["qwen3_5_graph.h"],
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_ops",
        ":qwen3_5_weights",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/examples/ops/transformer:transformer_ops",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:graph",
        "//tensor/models/common:decoder_forward_pass",
        "//tensor/models/common:transformer_blocks",
        "//tensor/utils:macros",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

# Runtime: backend-neutral forward pass (fixed-capacity cache graphs, host
# I/O mapping), the text-in / text-out runtime, one adapter per backend and
# the CLI.
cc_library(
    name = "qwen3_5_forward_pass",
    srcs = ["qwen3_5_forward_pass.cc"],
    hdrs = ["qwen3_5_forward_pass.h"],
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_graph",
        "//tensor",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:decoder_forward_pass",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

# copybara:uncomment_begin(google-only)
# cc_library(
#     name = "qwen3_5_execution_plan",
#     srcs = ["qwen3_5_execution_plan.cc"],
#     hdrs = ["qwen3_5_execution_plan.h"],
#     deps = [
#         ":qwen3_5_config",
#         ":qwen3_5_forward_pass",
#         ":qwen3_5_ops_execution_plan",
#         ":qwen3_5_weights",
#         "@com_google_absl//absl/container:flat_hash_map",
#         "@com_google_absl//absl/container:flat_hash_set",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:statusor",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/strings:string_view",
#         "@com_google_absl//absl/types:span",
#         "//third_party/odml/litert/agent/runner:execution_plan_hdr",
#         "//third_party/odml/litert/agent/runner:weight_loader",
#         "//third_party/odml/litert/agent/runner/core:loaded_weight_tensor",
#         "//tensor",
#         "//tensor:datatypes",
#         "//tensor/backends/execution_plan:arithmetic_execution_plan",
#         "//tensor/examples/ops/transformer:transformer_ops_execution_plan",
#         "//tensor/examples/utils:tensor_mapping",
#         "//tensor/internal:graph",
#         "//tensor/models/common:execution_plan_utils",
#         "//tensor/utils:macros",
#     ],
# )
#
# cc_test(
#     name = "qwen3_5_execution_plan_test",
#     srcs = ["qwen3_5_execution_plan_test.cc"],
#     deps = [
#         ":qwen3_5_config",
#         ":qwen3_5_execution_plan",
#         ":qwen3_5_forward_pass",
#         ":qwen3_5_ops_execution_plan",
#         ":qwen3_5_weights",
#         ":test_backends",
#         ":test_model",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/status:status_matchers",
#         "@com_google_absl//absl/types:span",
#         "//third_party/odml/litert/agent/runner:execution_plan",
#         "//third_party/odml/litert/agent/runner:io_buffer",
#         "//third_party/odml/litert/agent/runner:model_metadata",
#         "//third_party/odml/litert/agent/runner:resolved_execution_plan",
#         "//tensor/backends/execution_plan:arithmetic_execution_plan",
#         "//tensor/examples/ops/transformer:transformer_ops_execution_plan",
#         "//tensor/examples/utils:tensor_mapping",
#     ],
# )
# copybara:uncomment_end

cc_library(
    name = "qwen3_5_runtime",
    srcs = ["qwen3_5_runtime.cc"],
    hdrs = ["qwen3_5_runtime.h"],
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_forward_pass",
        ":qwen3_5_weights",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:text_decoder_runtime",
        "//tensor/models/common:weight_map",
        "//tensor/utils:macros",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

# Registers Qwen 3.5 with the Tensor API `DecoderRegistry`, for binaries that create
# decoders by `model_type` (e.g. the LiteRT-LM Tensor API executor).
cc_library(
    name = "qwen3_5_decoder",
    srcs = ["qwen3_5_decoder.cc"],
    deps = [
        ":qwen3_5_forward_pass",
        ":qwen3_5_graph",
        ":qwen3_5_ops_ml_drift",
        ":qwen3_5_runtime",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:tensor_api_decoder",
        "//tensor/models/common:traits_based_decoder",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
    alwayslink = 1,
)

cc_test(
    name = "qwen3_5_decoder_test",
    srcs = ["qwen3_5_decoder_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_decoder",  # buildcleaner: keep
        ":qwen3_5_forward_pass",
        ":qwen3_5_graph",
        ":qwen3_5_runtime",
        "//tensor/models/common:tensor_api_decoder",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_binary(
    name = "qwen3_5_main",
    srcs = ["qwen3_5_main.cc"],
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_forward_pass",
        ":qwen3_5_ops_ml_drift",
        ":qwen3_5_runtime",
        # copybara:uncomment "//devtools/rust:rust_okay_here",  # buildcleaner: keep
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "//tensor/examples/utils:initialization",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:text_decoder_cli",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common:ynnpack_runtime_backend",
        "//tensor/utils:macros",
    ],
)

cc_test(
    name = "qwen3_5_perf_smoke_test",
    srcs = ["qwen3_5_perf_smoke_test.cc"],
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_forward_pass",
        ":qwen3_5_runtime",
        ":test_model",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common/testing:text_decoder_perf_smoke_test_suite",
        "@com_google_googletest//:gtest_main",
    ],
)

# Synthetic attention-only models (tiny and Qwen3.5-0.8B sizes) with LCG
# weights that reference/attention_reference.py reproduces bit for bit.
cc_library(
    name = "test_model",
    testonly = True,
    srcs = ["test_model.cc"],
    hdrs = ["test_model.h"],
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_weights",
        "//tensor",
        "//tensor:datatypes",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings:string_view",
    ],
)

# Backend adapters shared by the tests: `test_backends` is the CPU (XNNPACK)
# adapter, `test_backends_ml_drift` the GPU (ML Drift) one.
cc_library(
    name = "test_backends",
    testonly = True,
    hdrs = ["test_backends.h"],
    deps = [
        "//tensor",
        "//tensor:buffer",
        "//tensor/backends/xnnpack:arithmetic",
        "//tensor/examples/ops/transformer:transformer_ops_xnnpack",
        "//tensor/runners/xnnpack:runner",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "test_backends_ml_drift",
    testonly = True,
    hdrs = ["test_backends_ml_drift.h"],
    deps = [
        ":qwen3_5_ops_ml_drift",
        ":test_backends",
        "//tensor",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/examples/ops/transformer:transformer_ops_ml_drift",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status:statusor",
        "@ml_drift//ml_drift/common:precision",
    ] + select({
        # ML Drift over Metal on macOS / iOS.
        "//litert:ios": [
            "//tensor/runners/ml_drift:compiled_ml_drift_metal_model_runner",
        ],
        "//litert:macos": [
            "//tensor/runners/ml_drift:compiled_ml_drift_metal_model_runner",
        ],
        "//conditions:default": [
            "//tensor/runners/ml_drift:compiled_ml_drift_model_runner",
            "//tensor/runners/ml_drift:ml_drift_cl_model_runner",
        ],
    }),
)

# The backend-parametrized graph tests (HF goldens at tiny and real sizes,
# causal mask, KV-cache decode step); instantiated per backend below.
cc_library(
    name = "qwen3_5_graph_test_suite",
    testonly = True,
    hdrs = ["qwen3_5_graph_test_suite.h"],
    data = [
        "testdata/real_size_attention_logits.txt",
        "testdata/real_size_hybrid_logits.txt",
    ],
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_forward_pass",
        ":qwen3_5_graph",
        ":test_backends",
        ":test_model",
        "//tensor",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common/testing:test_file_util",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

# CPU: the direct XNNPACK runner, plus the backend-independent unit tests.
cc_test(
    name = "qwen3_5_graph_test",
    srcs = ["qwen3_5_graph_xnnpack_test.cc"],
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_graph",
        ":qwen3_5_graph_test_suite",
        ":qwen3_5_ops",
        ":qwen3_5_weights",
        ":test_backends",
        ":test_model",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/internal:graph",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# GPU: the ML Drift runner over OpenCL, in FP32.
cc_test(
    name = "qwen3_5_graph_ml_drift_test",
    srcs = ["qwen3_5_graph_ml_drift_test.cc"],
    tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
    deps = [
        ":qwen3_5_graph_test_suite",
        ":test_backends",
        ":test_backends_ml_drift",
        "@com_google_googletest//:gtest_main",
    ],
)

# GPU: every building block of the attention/MLP graph, ML Drift vs XNNPACK on
# the same inputs, at the tiny and the Qwen3.5-0.8B attention sizes. Localizes
# a backend divergence to one op before the end-to-end graph test is consulted.
cc_test(
    name = "qwen3_5_op_parity_ml_drift_test",
    srcs = ["qwen3_5_op_parity_test.cc"],
    tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_forward_pass",
        ":qwen3_5_graph",
        ":qwen3_5_ops",
        ":qwen3_5_weights",
        ":test_backends",
        ":test_backends_ml_drift",
        ":test_model",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/examples/ops/transformer:transformer_ops",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:decoder_forward_pass",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

# macOS GPU (ML Drift over Metal) variants of the op parity and graph tests.
# Build and run with --config=darwin_arm64 on Apple Silicon macOS hosts with
# Metal support, e.g.:
#   bazel test -c opt --config=darwin_arm64 \
#     //tensor/models/qwen3_5:qwen3_5_op_parity_ml_drift_test_mac
# `manual` / `notap`: they only build and run for Apple targets.
cc_test(
    name = "qwen3_5_op_parity_ml_drift_test_mac",
    srcs = ["qwen3_5_op_parity_test.cc"],
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_forward_pass",
        ":qwen3_5_graph",
        ":qwen3_5_ops",
        ":qwen3_5_weights",
        ":test_backends",
        ":test_backends_ml_drift",
        ":test_model",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/examples/ops/transformer:transformer_ops",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:decoder_forward_pass",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "qwen3_5_graph_ml_drift_test_mac",
    srcs = ["qwen3_5_graph_ml_drift_test.cc"],
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":qwen3_5_graph_test_suite",
        ":test_backends",
        ":test_backends_ml_drift",
        "@com_google_googletest//:gtest_main",
    ],
)

# GPU: `Qwen3_5Runtime` on `MlDriftRuntimeBackend` (device-resident KV-cache
# and Gated DeltaNet state, chunked prefill, FP16) vs. XNNPACK on synthetic
# hybrid models; OpenCL on Linux, Metal in the `_mac` variant.
cc_test(
    name = "qwen3_5_runtime_ml_drift_test",
    srcs = ["qwen3_5_runtime_ml_drift_test.cc"],
    tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
    deps = [
        ":qwen3_5_forward_pass",
        ":qwen3_5_ops_ml_drift",
        ":qwen3_5_runtime",
        ":qwen3_5_weights",
        ":test_model",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common/testing:logit_matchers",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "qwen3_5_runtime_ml_drift_test_mac",
    srcs = ["qwen3_5_runtime_ml_drift_test.cc"],
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":qwen3_5_forward_pass",
        ":qwen3_5_ops_ml_drift",
        ":qwen3_5_runtime",
        ":qwen3_5_weights",
        ":test_model",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common/testing:logit_matchers",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# copybara:uncomment_begin(google-only)
# # iOS GPU (ML Drift over Metal) variants of the op parity and runtime tests as
# # XCTest bundles. By default they run on the iOS simulator; with
# # --define=lab_device=1 on a physical iOS device (e.g. iPhone 16 Pro):
# #   bazel test -c opt --config=ios_arm64 --define=lab_device=1 \
# #     //tensor/models/qwen3_5:qwen3_5_op_parity_ml_drift_test_ios
# cc_library(
#     name = "qwen3_5_op_parity_ml_drift_test_ios_lib",
#     testonly = True,
#     srcs = ["qwen3_5_op_parity_test.cc"],
#     linkstatic = True,
#     tags = [
#         "manual",
#         "nobuilder",
#         "notap",
#     ],
#     target_compatible_with = ["@platforms//os:ios"],
#     deps = [
#         ":qwen3_5_config",
#         ":qwen3_5_forward_pass",
#         ":qwen3_5_graph",
#         ":qwen3_5_ops",
#         ":qwen3_5_weights",
#         ":test_backends",
#         ":test_backends_ml_drift",
#         ":test_model",
#         "@com_google_googletest//:gtest",
#         "@com_google_absl//absl/log:absl_check",
#         "@com_google_absl//absl/log:absl_log",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:status_matchers",
#         "@com_google_absl//absl/status:statusor",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/strings:string_view",
#         "//tensor",
#         "//tensor:arithmetic",
#         "//tensor:datatypes",
#         "//tensor/examples/ops/transformer:transformer_ops",
#         "//tensor/examples/utils:tensor_mapping",
#         "//tensor/models/common:decoder_forward_pass",
#         "//tensor/utils:matchers",
#     ],
#     alwayslink = True,
# )
#
# ios_unit_test(
#     name = "qwen3_5_op_parity_ml_drift_test_ios",
#     minimum_os_version = "15.5",
#     runner = select({
#         "//devtools/mobileharness/platform/ios:lab_device": "//devtools/mobileharness/platform/ios:default",
#         "//conditions:default": "@build_bazel_rules_apple//apple/testing/default_runner:ios_default_runner",
#     }),
#     tags = [
#         "manual",
#         "notap",
#         "requires-mac-arch:silicon",
#     ],
#     test_host = "//tools/build_defs/apple/testing:ios_default_host",
#     deps = [
#         ":qwen3_5_op_parity_ml_drift_test_ios_lib",
#         "//third_party/objective_c/google_toolbox_for_mac:GTM_GoogleTestRunner_GTM_USING_XCTEST",
#     ],
# )
#
# cc_library(
#     name = "qwen3_5_runtime_ml_drift_test_ios_lib",
#     testonly = True,
#     srcs = ["qwen3_5_runtime_ml_drift_test.cc"],
#     linkstatic = True,
#     tags = [
#         "manual",
#         "nobuilder",
#         "notap",
#     ],
#     target_compatible_with = ["@platforms//os:ios"],
#     deps = [
#         ":qwen3_5_forward_pass",
#         ":qwen3_5_ops_ml_drift",
#         ":qwen3_5_runtime",
#         ":test_model",
#         "@com_google_googletest//:gtest",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:statusor",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/types:span",
#         "//tensor/examples/utils:tensor_mapping",
#         "//tensor/models/common:ml_drift_runtime_backend",
#         "//tensor/models/common:xnnpack_runtime_backend",
#         "//tensor/models/common/testing:logit_matchers",
#         "//tensor/utils:matchers",
#     ],
#     alwayslink = True,
# )
#
# ios_unit_test(
#     name = "qwen3_5_runtime_ml_drift_test_ios",
#     minimum_os_version = "15.5",
#     runner = select({
#         "//devtools/mobileharness/platform/ios:lab_device": "//devtools/mobileharness/platform/ios:default",
#         "//conditions:default": "@build_bazel_rules_apple//apple/testing/default_runner:ios_default_runner",
#     }),
#     tags = [
#         "manual",
#         "notap",
#         "requires-mac-arch:silicon",
#     ],
#     test_host = "//tools/build_defs/apple/testing:ios_default_host",
#     deps = [
#         ":qwen3_5_runtime_ml_drift_test_ios_lib",
#         "//third_party/objective_c/google_toolbox_for_mac:GTM_GoogleTestRunner_GTM_USING_XCTEST",
#     ],
# )
# copybara:uncomment_end

# Text-in / text-out on released Qwen3.5-0.8B checkpoints (bf16, and the
# compressed-tensors INT8 one), against the Hugging Face goldens of
# reference/text_reference.py. The checkpoints are not checked in, so the
# tests are `manual` and need `--test_arg=--model_dir=...` and
# `--test_arg=--w8a8_model_dir=...` (a variant skips without its checkpoint).
cc_library(
    name = "qwen3_5_text_test_suite",
    testonly = True,
    srcs = ["qwen3_5_text_test_suite.cc"],
    hdrs = ["qwen3_5_text_test_suite.h"],
    data = [
        "testdata/qwen3_5_0_8b_gguf_q4_0_text_goldens.json",
        "testdata/qwen3_5_0_8b_gguf_q4_k_m_text_goldens.json",
        "testdata/qwen3_5_0_8b_int8_text_goldens.json",
        "testdata/qwen3_5_0_8b_q4_0_text_goldens.json",
        "testdata/qwen3_5_0_8b_text_goldens.json",
        "testdata/qwen3_5_0_8b_w8a8_int8head_text_goldens.json",
    ],
    deps = [
        ":qwen3_5_forward_pass",
        ":qwen3_5_runtime",
        ":qwen3_5_weights",
        "//tensor/examples/utils:minijson",
        "//tensor/models/common/testing:test_file_util",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)

# CPU, runs where the checkpoint is (`local`).
cc_test(
    name = "qwen3_5_text_test",
    timeout = "eternal",
    srcs = ["qwen3_5_text_xnnpack_test.cc"],
    tags = [
        "local",
        "manual",
    ],
    deps = [
        ":qwen3_5_forward_pass",
        ":qwen3_5_text_test_suite",
        ":qwen3_5_weights",
        "//tensor/models/common:xnnpack_runtime_backend",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

# GPU. Needs `--test_arg=--model_dir=/path/to/Qwen3.5-0.8B` (skips without it).
cc_test(
    name = "qwen3_5_text_ml_drift_test",
    size = "enormous",
    timeout = "eternal",
    srcs = ["qwen3_5_text_ml_drift_test.cc"],
    shard_count = 6,
    tags = [
        "manual",
        "notap",
        "requires-gpu-sm90",
    ],
    deps = [
        ":qwen3_5_forward_pass",
        ":qwen3_5_ops_ml_drift",
        ":qwen3_5_text_test_suite",
        ":qwen3_5_weights",
        "//tensor/models/common:ml_drift_runtime_backend",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

# Hermetic CI tests of `Qwen3_5Runtime` (prefill, fixed-capacity KV-cache
# decode step, state handoff, and greedy generation) on synthetic models.
cc_library(
    name = "qwen3_5_test_fixture",
    testonly = True,
    hdrs = ["qwen3_5_test_fixture.h"],
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_forward_pass",
        ":qwen3_5_runtime",
        ":test_model",
        "//tensor/models/common:xnnpack_runtime_backend",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "qwen3_5_golden_ml_drift_test",
    srcs = ["qwen3_5_golden_ml_drift_test.cc"],
    data = ["testdata/qwen3_5_teacher_forced_goldens.textproto"],
    tags = ["requires-gpu-sm90"],
    deps = [
        ":qwen3_5_forward_pass",
        ":qwen3_5_ops_ml_drift",
        ":qwen3_5_test_fixture",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common/testing:logit_matchers",
        "//tensor/models/common/testing:teacher_forced_golden",
        "//tensor/models/common/testing:text_decoder_golden_test_suite",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "qwen3_5_runtime_test",
    srcs = ["qwen3_5_runtime_test.cc"],
    data = ["testdata/qwen3_5_teacher_forced_goldens.textproto"],
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_forward_pass",
        ":qwen3_5_runtime",
        ":qwen3_5_test_fixture",
        ":qwen3_5_weights",
        ":test_model",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:type_id",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common:ynnpack_runtime_backend",
        "//tensor/models/common/testing:text_decoder_golden_test_suite",
        "//tensor/models/common/testing:text_decoder_runtime_test_suite",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# Device-free lowering checks (synthetic ML Drift `GpuInfo`).
cc_test(
    name = "qwen3_5_ops_ml_drift_lowering_test",
    srcs = ["qwen3_5_ops_ml_drift_lowering_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":qwen3_5_config",
        ":qwen3_5_ops",
        ":qwen3_5_ops_ml_drift",
        "//tensor",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/backends/ml_drift:ml_drift_conversion",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)
