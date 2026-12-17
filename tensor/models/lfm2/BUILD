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

# LFM2 / LFM2.5 text decoder on the LiteRT Tensor API, built on the
# model-agnostic scaffold in //tensor/models/common.
# See README.md for the architecture card and the bring-up status.

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
# copybara:uncomment load("@build_bazel_rules_apple//apple:ios.bzl", "ios_unit_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

exports_files(["testdata/lfm2_5_1_2b_config.json"])

cc_library(
    name = "lfm2_config",
    srcs = ["lfm2_config.cc"],
    hdrs = ["lfm2_config.h"],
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
    name = "lfm2_config_test",
    srcs = ["lfm2_config_test.cc"],
    data = ["testdata/lfm2_5_1_2b_config.json"],
    deps = [
        ":lfm2_config",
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
    name = "lfm2_weights",
    srcs = ["lfm2_weights.cc"],
    hdrs = ["lfm2_weights.h"],
    deps = [
        ":lfm2_config",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:weight_map",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "lfm2_ops_graph",
    hdrs = ["lfm2_ops_graph.h"],
    deps = [
        "//tensor/internal:graph",
        "//tensor/models/common:transformer_ops_graph",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "lfm2_ops",
    hdrs = ["lfm2_ops.h"],
    deps = [
        ":lfm2_ops_graph",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/internal:arithmetic_helpers",
        "//tensor/internal:graph",
        "//tensor/models/common:transformer_blocks",
        "@com_google_absl//absl/types:source_location",
    ],
)

cc_library(
    name = "lfm2_ops_ml_drift",
    srcs = ["lfm2_ops_ml_drift.cc"],
    hdrs = ["lfm2_ops_ml_drift.h"],
    deps = [
        ":lfm2_ops_graph",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/examples/ops/transformer:transformer_ops_ml_drift",
        "//tensor/internal:graph",
        "//tensor/internal:mixin",
        "//tensor/models/common:transformer_ops_ml_drift",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:gpu_operation",
    ],
)

cc_library(
    name = "lfm2_graph",
    hdrs = ["lfm2_graph.h"],
    deps = [
        ":lfm2_config",
        ":lfm2_ops",
        ":lfm2_weights",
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

cc_library(
    name = "lfm2_forward_pass",
    srcs = ["lfm2_forward_pass.cc"],
    hdrs = ["lfm2_forward_pass.h"],
    deps = [
        ":lfm2_config",
        ":lfm2_graph",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:decoder_forward_pass",
        "@com_google_absl//absl/status:statusor",
    ],
)

# copybara:uncomment_begin(google-only)
# cc_library(
#     name = "lfm2_execution_plan",
#     srcs = ["lfm2_execution_plan.cc"],
#     hdrs = ["lfm2_execution_plan.h"],
#     deps = [
#         ":lfm2_config",
#         ":lfm2_forward_pass",
#         ":lfm2_weights",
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
#         "//tensor:arithmetic_graph",
#         "//tensor:datatypes",
#         "//tensor/backends/execution_plan:arithmetic_execution_plan",
#         "//tensor/examples/ops/transformer:transformer_ops_execution_plan",
#         "//tensor/examples/ops/transformer:transformer_ops_graph",
#         "//tensor/examples/utils:tensor_mapping",
#         "//tensor/internal:graph",
#         "//tensor/models/common:execution_plan_utils",
#         "//tensor/utils:macros",
#     ],
# )
#
# cc_test(
#     name = "lfm2_execution_plan_test",
#     srcs = ["lfm2_execution_plan_test.cc"],
#     deps = [
#         ":lfm2_config",
#         ":lfm2_execution_plan",
#         ":lfm2_forward_pass",
#         ":lfm2_weights",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/status:status_matchers",
#         "@com_google_absl//absl/strings:string_view",
#         "@com_google_absl//absl/types:span",
#         "//third_party/odml/litert/agent/runner:execution_plan",
#         "//third_party/odml/litert/agent/runner:model_metadata",
#         "//third_party/odml/litert/agent/runner:resolved_execution_plan",
#         "//tensor/backends/execution_plan:arithmetic_execution_plan",
#         "//tensor/backends/xnnpack:arithmetic",
#         "//tensor/examples/ops/transformer:transformer_ops_execution_plan",
#         "//tensor/examples/ops/transformer:transformer_ops_xnnpack",
#         "//tensor/examples/utils:tensor_mapping",
#         "//tensor/models/common:weight_hooks",
#         "//tensor/models/common:weight_map",
#     ],
# )
# copybara:uncomment_end

cc_library(
    name = "lfm2_runtime",
    srcs = ["lfm2_runtime.cc"],
    hdrs = ["lfm2_runtime.h"],
    deps = [
        ":lfm2_config",
        ":lfm2_forward_pass",
        ":lfm2_weights",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:text_decoder_runtime",
        "//tensor/models/common:weight_hooks",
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

# Registers LFM 2 with the Tensor API `DecoderRegistry`, for binaries that create
# decoders by `model_type` (e.g. the LiteRT-LM Tensor API executor).
cc_library(
    name = "lfm2_decoder",
    srcs = ["lfm2_decoder.cc"],
    deps = [
        ":lfm2_forward_pass",
        ":lfm2_ops_ml_drift",
        ":lfm2_runtime",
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
    name = "lfm2_decoder_test",
    srcs = ["lfm2_decoder_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":lfm2_config",
        ":lfm2_decoder",  # buildcleaner: keep
        ":lfm2_forward_pass",
        ":lfm2_runtime",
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

cc_library(
    name = "lfm2_test_fixture",
    testonly = True,
    hdrs = ["lfm2_test_fixture.h"],
    deps = [
        ":lfm2_config",
        ":lfm2_forward_pass",
        ":lfm2_runtime",
        "//tensor/models/common:xnnpack_runtime_backend",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "lfm2_runtime_test",
    srcs = ["lfm2_runtime_test.cc"],
    data = ["testdata/lfm2_teacher_forced_goldens.textproto"],
    deps = [
        ":lfm2_config",
        ":lfm2_forward_pass",
        ":lfm2_runtime",
        ":lfm2_test_fixture",
        ":lfm2_weights",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common:ynnpack_runtime_backend",
        "//tensor/models/common/testing:text_decoder_golden_test_suite",
        "//tensor/models/common/testing:text_decoder_runtime_test_suite",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "lfm2_perf_smoke_test",
    srcs = ["lfm2_perf_smoke_test.cc"],
    deps = [
        ":lfm2_config",
        ":lfm2_forward_pass",
        ":lfm2_runtime",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common/testing:text_decoder_perf_smoke_test_suite",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "lfm2_golden_ml_drift_test",
    srcs = ["lfm2_golden_ml_drift_test.cc"],
    data = ["testdata/lfm2_teacher_forced_goldens.textproto"],
    tags = ["requires-gpu-sm90"],
    deps = [
        ":lfm2_forward_pass",
        ":lfm2_ops_ml_drift",
        ":lfm2_test_fixture",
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
    name = "lfm2_runtime_ml_drift_test",
    srcs = ["lfm2_runtime_ml_drift_test.cc"],
    tags = ["requires-gpu-sm90"],
    deps = [
        ":lfm2_config",
        ":lfm2_forward_pass",
        ":lfm2_ops_ml_drift",
        ":lfm2_runtime",
        ":lfm2_weights",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/examples/ops/transformer:transformer_ops",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:transformer_blocks",
        "//tensor/models/common:transformer_ops_ml_drift",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/runners/ml_drift:compiled_ml_drift_model_runner",
        "//tensor/runners/ml_drift:ml_drift_cl_model_runner",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:precision",
    ],
)

cc_test(
    name = "lfm2_runtime_ml_drift_grouped_moe_test",
    srcs = ["lfm2_runtime_ml_drift_test.cc"],
    args = ["--gunit_filter=*Moe*"],
    # Forces the token-grouped Sparse MoE prefill kernels on short prompts so
    # the quantization modes they do not support (zero-point, Int8Block32)
    # are checked to fall back to the per-token kernels.
    env = {"LRT_MOE_GROUPED_MIN_TOKENS": "2"},
    tags = ["requires-gpu-sm90"],
    deps = [
        ":lfm2_config",
        ":lfm2_forward_pass",
        ":lfm2_ops_ml_drift",
        ":lfm2_runtime",
        ":lfm2_weights",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/examples/ops/transformer:transformer_ops",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:transformer_blocks",
        "//tensor/models/common:transformer_ops_ml_drift",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/runners/ml_drift:compiled_ml_drift_model_runner",
        "//tensor/runners/ml_drift:ml_drift_cl_model_runner",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:precision",
    ],
)

cc_test(
    name = "lfm2_runtime_ml_drift_test_mac",
    srcs = ["lfm2_runtime_ml_drift_test.cc"],
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":lfm2_config",
        ":lfm2_forward_pass",
        ":lfm2_ops_ml_drift",
        ":lfm2_runtime",
        ":lfm2_weights",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# copybara:uncomment_begin(google-only)
# cc_library(
#     name = "lfm2_runtime_ml_drift_test_ios_lib",
#     testonly = True,
#     srcs = ["lfm2_runtime_ml_drift_test.cc"],
#     linkstatic = True,
#     tags = [
#         "manual",
#         "nobuilder",
#         "notap",
#     ],
#     target_compatible_with = ["@platforms//os:ios"],
#     deps = [
#         ":lfm2_config",
#         ":lfm2_forward_pass",
#         ":lfm2_ops_ml_drift",
#         ":lfm2_runtime",
#         ":lfm2_weights",
#         "@com_google_googletest//:gtest",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:statusor",
#         "@com_google_absl//absl/strings:string_view",
#         "@com_google_absl//absl/types:span",
#         "//tensor",
#         "//tensor:buffer",
#         "//tensor:datatypes",
#         "//tensor/examples/utils:tensor_mapping",
#         "//tensor/models/common:ml_drift_runtime_backend",
#         "//tensor/models/common:weight_hooks",
#         "//tensor/models/common:xnnpack_runtime_backend",
#         "//tensor/utils:matchers",
#     ],
#     alwayslink = True,
# )
#
# ios_unit_test(
#     name = "lfm2_runtime_ml_drift_test_ios",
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
#         ":lfm2_runtime_ml_drift_test_ios_lib",
#         "//third_party/objective_c/google_toolbox_for_mac:GTM_GoogleTestRunner_GTM_USING_XCTEST",
#     ],
# )
# copybara:uncomment_end

cc_binary(
    name = "lfm2_main",
    srcs = ["lfm2_main.cc"],
    deps = [
        ":lfm2_config",
        ":lfm2_forward_pass",
        ":lfm2_ops_ml_drift",
        ":lfm2_runtime",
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
