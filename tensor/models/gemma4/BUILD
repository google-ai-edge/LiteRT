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

# Gemma 4 text decoder family (`E2B`, `E4B`, `26B-A4B` MoE, `31B`) on the LiteRT
# Tensor API, built on the model-agnostic scaffold in
# //tensor/models/common.
# See README.md for the architecture card and weight mapping table.

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
# copybara:uncomment load("@build_bazel_rules_apple//apple:ios.bzl", "ios_unit_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

exports_files([
    "testdata/gemma4_26b_a4b_config.json",
    "testdata/gemma4_31b_config.json",
    "testdata/gemma4_e2b_config.json",
    "testdata/gemma4_e4b_config.json",
])

cc_library(
    name = "gemma4_config",
    srcs = ["gemma4_config.cc"],
    hdrs = ["gemma4_config.h"],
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
    name = "gemma4_config_test",
    srcs = ["gemma4_config_test.cc"],
    data = [
        "testdata/gemma4_26b_a4b_config.json",
        "testdata/gemma4_31b_config.json",
        "testdata/gemma4_e2b_config.json",
        "testdata/gemma4_e4b_config.json",
    ],
    deps = [
        ":gemma4_config",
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
    name = "gemma4_weights",
    srcs = ["gemma4_weights.cc"],
    hdrs = ["gemma4_weights.h"],
    deps = [
        ":gemma4_config",
        "//tensor",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:weight_map",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "gemma4_weights_test",
    srcs = ["gemma4_weights_test.cc"],
    deps = [
        ":gemma4_config",
        ":gemma4_weights",
        "//tensor",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:weight_map",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "gemma4_graph",
    hdrs = ["gemma4_graph.h"],
    deps = [
        ":gemma4_config",
        ":gemma4_weights",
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
    name = "gemma4_forward_pass",
    srcs = ["gemma4_forward_pass.cc"],
    hdrs = ["gemma4_forward_pass.h"],
    deps = [
        ":gemma4_config",
        ":gemma4_graph",
        "//tensor",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:decoder_forward_pass",
        "//tensor/models/common:transformer_blocks",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "gemma4_tflite",
    srcs = ["gemma4_tflite.cc"],
    hdrs = ["gemma4_tflite.h"],
    deps = [
        ":gemma4_config",
        ":gemma4_weights",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:graph",
        "//tensor/models/common:tflite_weight_source",
        "//tensor/models/common:weight_hooks",
        "//tensor/utils:macros",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "gemma4_runtime",
    srcs = ["gemma4_runtime.cc"],
    hdrs = ["gemma4_runtime.h"],
    deps = [
        ":gemma4_config",
        ":gemma4_forward_pass",
        ":gemma4_tflite",
        ":gemma4_weights",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:text_decoder_runtime",
        "//tensor/models/common:tflite_weight_source",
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

# Registers Gemma 4 ("gemma4" and "gemma4_text") with the Tensor API
# `DecoderRegistry`, for binaries that create decoders by `model_type` (e.g.
# the LiteRT-LM Tensor API executor).
cc_library(
    name = "gemma4_decoder",
    srcs = ["gemma4_decoder.cc"],
    deps = [
        ":gemma4_forward_pass",
        ":gemma4_runtime",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:tensor_api_decoder",
        "//tensor/models/common:traits_based_decoder",
        "//tensor/models/common:transformer_ops_ml_drift",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common:ynnpack_runtime_backend",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = 1,
)

cc_test(
    name = "gemma4_tflite_test",
    srcs = ["gemma4_tflite_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":gemma4_config",
        ":gemma4_decoder",  # buildcleaner: keep
        ":gemma4_forward_pass",
        ":gemma4_runtime",
        ":gemma4_tflite",
        ":gemma4_weights",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:tensor_api_decoder",
        "//tensor/models/common:tflite_weight_source",
        "//tensor/models/common:transformer_ops_ml_drift",
        "//tensor/models/common:weight_map",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common:ynnpack_runtime_backend",
        "//tensor/utils:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

cc_test(
    name = "gemma4_tflite_gpu_test",
    srcs = ["gemma4_tflite_test.cc"],
    copts = ["-DLITERT_GEMMA4_TEST_GPU"],
    tags = ["requires-gpu-sm90"],
    deps = [
        ":gemma4_config",
        ":gemma4_decoder",  # buildcleaner: keep
        ":gemma4_forward_pass",
        ":gemma4_runtime",
        ":gemma4_tflite",
        ":gemma4_weights",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:ml_drift_runtime_backend",  # buildcleaner: keep
        "//tensor/models/common:tensor_api_decoder",
        "//tensor/models/common:tflite_weight_source",
        "//tensor/models/common:transformer_ops_ml_drift",  # buildcleaner: keep
        "//tensor/models/common:weight_map",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common:ynnpack_runtime_backend",
        "//tensor/utils:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:scoped_mock_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

cc_test(
    name = "gemma4_decoder_test",
    srcs = ["gemma4_decoder_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":gemma4_config",
        ":gemma4_decoder",  # buildcleaner: keep
        ":gemma4_forward_pass",
        ":gemma4_runtime",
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
    name = "gemma4_test_fixture",
    testonly = True,
    hdrs = ["gemma4_test_fixture.h"],
    deps = [
        ":gemma4_config",
        ":gemma4_forward_pass",
        ":gemma4_runtime",
        "//tensor/models/common:xnnpack_runtime_backend",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "gemma4_runtime_test",
    srcs = ["gemma4_runtime_test.cc"],
    data = ["testdata/gemma4_teacher_forced_goldens.textproto"],
    tags = ["no_oss"],
    deps = [
        ":gemma4_config",
        ":gemma4_forward_pass",
        ":gemma4_runtime",
        ":gemma4_test_fixture",
        ":gemma4_weights",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:graph",
        "//tensor/models/common:decoder_forward_pass",
        "//tensor/models/common:transformer_blocks",
        "//tensor/models/common:transformer_ops_graph",
        "//tensor/models/common:transformer_ops_ml_drift",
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
        "@ml_drift//ml_drift/common:gpu_info",
    ],
)

cc_test(
    name = "gemma4_perf_smoke_test",
    srcs = ["gemma4_perf_smoke_test.cc"],
    deps = [
        ":gemma4_config",
        ":gemma4_forward_pass",
        ":gemma4_runtime",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common/testing:text_decoder_perf_smoke_test_suite",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "gemma4_golden_ml_drift_test",
    srcs = ["gemma4_golden_ml_drift_test.cc"],
    data = ["testdata/gemma4_teacher_forced_goldens.textproto"],
    tags = ["requires-gpu-sm90"],
    deps = [
        ":gemma4_forward_pass",
        ":gemma4_test_fixture",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:transformer_ops_ml_drift",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common/testing:logit_matchers",
        "//tensor/models/common/testing:teacher_forced_golden",
        "//tensor/models/common/testing:text_decoder_golden_test_suite",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "gemma4_runtime_ml_drift_test",
    srcs = ["gemma4_runtime_ml_drift_test.cc"],
    tags = ["requires-gpu-sm90"],
    deps = [
        ":gemma4_config",
        ":gemma4_forward_pass",
        ":gemma4_runtime",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:transformer_ops_ml_drift",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# The same test on ML Drift over WebGPU (Dawn Vulkan).
cc_test(
    name = "gemma4_runtime_ml_drift_webgpu_test",
    srcs = ["gemma4_runtime_ml_drift_test.cc"],
    # The MoE kernels use preprocessor macros that ML Drift's WGSL translation
    # does not support yet.
    args = ["--gunit_filter=-*Moe*"],
    # The tolerances assume FP32 arithmetic (the OpenCL test runs FP32 on GPUs
    # without cl_khr_fp16); WebGPU otherwise runs FP16 arithmetic.
    env = {
        "LRT_F32F16": "1",
        "LRT_GPU_API": "webgpu",
    },
    tags = ["requires-gpu-sm90-full"],  # Vulkan
    deps = [
        ":gemma4_config",
        ":gemma4_forward_pass",
        ":gemma4_runtime",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:transformer_ops_ml_drift",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/utils:matchers",
        # copybara:uncomment "//third_party/vulkan_loader",
    ],
)

cc_test(
    name = "gemma4_runtime_ml_drift_test_mac",
    srcs = ["gemma4_runtime_ml_drift_test.cc"],
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":gemma4_config",
        ":gemma4_forward_pass",
        ":gemma4_runtime",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:transformer_ops_ml_drift",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "mobile_quality_test",
    srcs = ["mobile_quality_test.cc"],
    deps = [
        ":gemma4_runtime",
        ":mobile_quality",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# copybara:uncomment_begin(google-only)
# cc_library(
#     name = "gemma4_runtime_ml_drift_test_ios_lib",
#     testonly = True,
#     srcs = ["gemma4_runtime_ml_drift_test.cc"],
#     linkstatic = True,
#     tags = [
#         "manual",
#         "nobuilder",
#         "notap",
#     ],
#     target_compatible_with = ["@platforms//os:ios"],
#     deps = [
#         ":gemma4_config",
#         ":gemma4_forward_pass",
#         ":gemma4_runtime",
#         "@com_google_googletest//:gtest",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/types:span",
#         "//tensor/models/common:ml_drift_runtime_backend",
#         "//tensor/models/common:transformer_ops_ml_drift",
#         "//tensor/models/common:weight_hooks",
#         "//tensor/models/common:xnnpack_runtime_backend",
#         "//tensor/utils:matchers",
#     ],
#     alwayslink = True,
# )
#
# copybara:uncomment_end

cc_library(
    name = "mobile_quality",
    srcs = ["mobile_quality.cc"],
    hdrs = ["mobile_quality.h"],
    deps = [
        ":gemma4_runtime",
        "//tensor/utils:macros",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

# copybara:uncomment_begin(google-only)
# ios_unit_test(
#     name = "gemma4_runtime_ml_drift_test_ios",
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
#         ":gemma4_runtime_ml_drift_test_ios_lib",
#         "//third_party/objective_c/google_toolbox_for_mac:GTM_GoogleTestRunner_GTM_USING_XCTEST",
#     ],
# )
# copybara:uncomment_end

cc_binary(
    name = "gemma4_main",
    srcs = ["gemma4_main.cc"],
    deps = [
        ":gemma4_config",
        ":gemma4_forward_pass",
        ":gemma4_runtime",
        ":mobile_quality",
        "//tensor/examples/utils:initialization",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:text_decoder_cli",
        "//tensor/models/common:transformer_ops_ml_drift",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common:ynnpack_runtime_backend",
        "//tensor/utils:macros",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)
