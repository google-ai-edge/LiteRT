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

# Dense Qwen3 text decoder (Qwen3-0.6B / 1.7B / 4B / 8B) on the LiteRT Tensor
# API, built on the model-agnostic scaffold in
# //tensor/models/common. See README.md for the
# architecture card and the bring-up status.

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "qwen3_config",
    srcs = ["qwen3_config.cc"],
    hdrs = ["qwen3_config.h"],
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
    name = "qwen3_config_test",
    srcs = ["qwen3_config_test.cc"],
    data = [
        "testdata/qwen3_0_6b_config.json",
        "testdata/qwen3_4b_config.json",
    ],
    deps = [
        ":qwen3_config",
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
    name = "qwen3_weights",
    srcs = ["qwen3_weights.cc"],
    hdrs = ["qwen3_weights.h"],
    deps = [
        ":qwen3_config",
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
    name = "qwen3_graph",
    hdrs = ["qwen3_graph.h"],
    deps = [
        ":qwen3_config",
        ":qwen3_weights",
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
    name = "qwen3_forward_pass",
    srcs = ["qwen3_forward_pass.cc"],
    hdrs = ["qwen3_forward_pass.h"],
    deps = [
        ":qwen3_config",
        ":qwen3_graph",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:decoder_forward_pass",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "qwen3_runtime",
    srcs = ["qwen3_runtime.cc"],
    hdrs = ["qwen3_runtime.h"],
    deps = [
        ":qwen3_config",
        ":qwen3_forward_pass",
        ":qwen3_weights",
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

# Registers Qwen3 with the Tensor API `DecoderRegistry`, for binaries that
# create decoders by `model_type` (e.g. the LiteRT-LM Tensor API executor).
cc_library(
    name = "qwen3_decoder",
    srcs = ["qwen3_decoder.cc"],
    deps = [
        ":qwen3_forward_pass",
        ":qwen3_runtime",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:tensor_api_decoder",
        "//tensor/models/common:traits_based_decoder",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
    ],
    alwayslink = 1,
)

cc_test(
    name = "qwen3_decoder_test",
    srcs = ["qwen3_decoder_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":qwen3_config",
        ":qwen3_decoder",  # buildcleaner: keep
        ":qwen3_forward_pass",
        ":qwen3_runtime",
        "//tensor/models/common:tensor_api_decoder",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# Shared by the CPU and GPU runtime tests: the tiny / real-size synthetic
# configurations and the Hugging Face goldens of reference/qwen3_reference.py
# (synthetic weights; the checkpoints are not checked in).
cc_library(
    name = "qwen3_test_util",
    testonly = True,
    srcs = ["qwen3_test_util.cc"],
    hdrs = ["qwen3_test_util.h"],
    data = ["testdata/qwen3_synthetic_hf_goldens.json"],
    deps = [
        ":qwen3_config",
        ":qwen3_runtime",
        "//tensor/examples/utils:minijson",
        "//tensor/models/common/testing:logit_matchers",
        "//tensor/models/common/testing:test_file_util",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "qwen3_test_fixture",
    testonly = True,
    hdrs = ["qwen3_test_fixture.h"],
    deps = [
        ":qwen3_config",
        ":qwen3_forward_pass",
        ":qwen3_runtime",
        ":qwen3_test_util",
        "//tensor/models/common:xnnpack_runtime_backend",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "qwen3_runtime_test",
    srcs = ["qwen3_runtime_test.cc"],
    data = ["testdata/qwen3_teacher_forced_goldens.textproto"],
    deps = [
        ":qwen3_config",
        ":qwen3_forward_pass",
        ":qwen3_runtime",
        ":qwen3_test_fixture",
        ":qwen3_test_util",
        ":qwen3_weights",
        "//tensor",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:weight_hooks",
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
    name = "qwen3_golden_ml_drift_test",
    srcs = ["qwen3_golden_ml_drift_test.cc"],
    data = ["testdata/qwen3_teacher_forced_goldens.textproto"],
    tags = ["requires-gpu-sm90"],
    deps = [
        ":qwen3_forward_pass",
        ":qwen3_test_fixture",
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
    name = "qwen3_perf_smoke_test",
    srcs = ["qwen3_perf_smoke_test.cc"],
    deps = [
        ":qwen3_config",
        ":qwen3_forward_pass",
        ":qwen3_runtime",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common/testing:text_decoder_perf_smoke_test_suite",
        "@com_google_googletest//:gtest_main",
    ],
)

# GPU: `Qwen3Runtime` on `MlDriftRuntimeBackend` (device-resident KV caches,
# the fused QKV / QK-norm + RoPE / SDPA kernels) against the HF goldens and
# XNNPACK; OpenCL on Linux, Metal in the `_mac` variant.
cc_test(
    name = "qwen3_runtime_ml_drift_test",
    srcs = ["qwen3_runtime_ml_drift_test.cc"],
    tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
    deps = [
        ":qwen3_config",
        ":qwen3_forward_pass",
        ":qwen3_runtime",
        ":qwen3_test_util",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common/testing:text_decoder_runtime_test_suite",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "qwen3_runtime_ml_drift_test_mac",
    srcs = ["qwen3_runtime_ml_drift_test.cc"],
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":qwen3_config",
        ":qwen3_forward_pass",
        ":qwen3_runtime",
        ":qwen3_test_util",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common/testing:text_decoder_runtime_test_suite",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_binary(
    name = "qwen3_main",
    srcs = ["qwen3_main.cc"],
    deps = [
        ":qwen3_config",
        ":qwen3_forward_pass",
        ":qwen3_runtime",
        "//tensor/examples/utils:initialization",
        "//tensor/models/common:ml_drift_runtime_backend",
        "//tensor/models/common:text_decoder_cli",
        "//tensor/models/common:xnnpack_runtime_backend",
        "//tensor/models/common:ynnpack_runtime_backend",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)
