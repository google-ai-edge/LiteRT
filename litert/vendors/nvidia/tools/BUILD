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

# Model tools that are kept with the NVIDIA backend but do not depend on it:
# nothing here needs CUDA, TensorRT or a GPU.

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//litert:__subpackages__"],
)

# Region patterns and their matcher: no file I/O, usable from a compiler
# plugin.
cc_library(
    name = "carve_pattern",
    srcs = [
        "carve_builtin_patterns.cc",
        "carve_pattern.cc",
    ],
    hdrs = ["carve_pattern.h"],
    deps = [
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/core/model",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
    ],
)

cc_library(
    name = "carve_model",
    srcs = ["carve_model.cc"],
    hdrs = ["carve_model.h"],
    deps = [
        ":carve_pattern",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/core:build_stamp",
        "//litert/core/model",
        "//litert/core/model:model_load",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
    ],
)

# The checks on a carved model: structure from the two files, and a run of
# both on the CPU.
cc_library(
    name = "carve_verify",
    srcs = ["carve_verify.cc"],
    hdrs = ["carve_verify.h"],
    deps = [
        ":carve_model",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/util:flatbuffer_tools",
        "//tflite:framework",
        "//tflite/c:common",
        "//tflite/delegates/xnnpack:xnnpack_delegate",
        "//tflite/kernels:builtin_ops",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/hash",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers",
    ],
)

# Reading and writing .tflite files and LiteRT-LM containers.
cc_library(
    name = "carve_container",
    srcs = ["carve_container.cc"],
    hdrs = ["carve_container.h"],
    deps = [
        ":carve_model",
        "//litert/cc:litert_buffer_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

# The tool: carve --model=IN --output=OUT (the guide is in carve_main.cc).
cc_binary(
    name = "carve",
    srcs = ["carve_main.cc"],
    deps = [
        ":carve_container",
        ":carve_model",
        ":carve_pattern",
        ":carve_verify",
        "//litert/cc:litert_buffer_ref",
        "//tflite:framework",
        "//tflite:stderr_reporter",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/flags:usage",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

# A CPU reference for recorded steps of another backend, with LiteRT-LM's CPU
# settings. Build it as the LiteRT-LM CLI is built (from the LiteRT-LM
# workspace with this tree as @litert) to get the CLI's XNNPACK.
cc_binary(
    name = "cpu_replay",
    srcs = ["cpu_replay.cc"],
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/options:litert_cpu_options",
        "//litert/cc/options:litert_runtime_options",
        "//tflite/delegates/xnnpack:xnnpack_delegate",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
    ],
)

cc_library(
    name = "carve_test_util",
    testonly = True,
    srcs = ["carve_test_util.cc"],
    hdrs = ["carve_test_util.h"],
    deps = [
        ":carve_model",
        "//litert/cc:litert_buffer_ref",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
    ],
)

cc_test(
    name = "carve_pattern_test",
    srcs = ["carve_pattern_test.cc"],
    deps = [
        ":carve_pattern",
        ":carve_test_util",
        "//litert/c:litert_op_code",
        "//litert/core/model",
        "//litert/core/model:model_load",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

cc_test(
    name = "carve_model_test",
    srcs = ["carve_model_test.cc"],
    deps = [
        ":carve_model",
        ":carve_pattern",
        ":carve_test_util",
        ":carve_verify",
        "//litert/core/model",
        "//litert/core/model:model_load",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

cc_test(
    name = "carve_container_test",
    srcs = ["carve_container_test.cc"],
    deps = [
        ":carve_container",
        ":carve_model",
        ":carve_pattern",
        ":carve_test_util",
        "//litert/cc:litert_buffer_ref",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

# A TFLite model writer and the QSA decompositions of the artifact tools.
cc_library(
    name = "tflite_builder",
    hdrs = [
        "qsa_decompositions.h",
        "tflite_builder.h",
    ],
    deps = [
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
    ],
)

# A model with Qwen 4's attention layers at reduced sizes, its CPU and NVIDIA
# runs and their comparison (qsa_artifact.cc).
cc_binary(
    name = "qsa_artifact",
    srcs = ["qsa_artifact.cc"],
    deps = [
        ":tflite_builder",
        "//litert/c:litert_common",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
    ],
)

# A whole Qwen 4 (qwen4_exp) text model at reduced sizes, its runs on LiteRT's
# CPU and through the NVIDIA plugin, and their comparison (qwen4_artifact.cc).
cc_binary(
    name = "qwen4_artifact",
    srcs = ["qwen4_artifact.cc"],
    deps = [
        ":tflite_builder",
        "//litert/c:litert_common",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_opaque_options",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/experimental/custom_ops/gated_delta_net:gated_delta_update_litert_custom_op",
        "//litert/vendors/nvidia:cache_layout",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
    ],
)

# The same at the real model's widths, for timing (QWEN4_ARTIFACT_WIDE).
cc_binary(
    name = "qwen4_artifact_wide",
    srcs = ["qwen4_artifact.cc"],
    copts = ["-DQWEN4_ARTIFACT_WIDE"],
    deps = [
        ":tflite_builder",
        "//litert/c:litert_common",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_opaque_options",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/experimental/custom_ops/gated_delta_net:gated_delta_update_litert_custom_op",
        "//litert/vendors/nvidia:cache_layout",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
    ],
)

# The signatures of a language model on LiteRT's CPU and through the NVIDIA
# plugin, one scripted trajectory per run, and the comparison of two runs
# (signature_check.h).
cc_library(
    name = "signature_check_lib",
    srcs = [
        "signature_check_compare.cc",
        "signature_check_index.h",
        "signature_check_model.cc",
        "signature_check_model.h",
        "signature_check_run.cc",
    ],
    hdrs = ["signature_check.h"],
    deps = [
        ":carve_container",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_opaque_options",
        "//litert/cc:litert_options",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/internal:scoped_file",
        "//litert/cc/options:litert_cpu_options",
        "//litert/cc/options:litert_magic_number_options",
        "//litert/cc/options:litert_runtime_options",
        "//litert/experimental/custom_ops/gated_delta_net:gated_delta_update_litert_custom_op",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:windows_compat",
        "//tflite/delegates/xnnpack:xnnpack_delegate",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers",
    ],
)

cc_binary(
    name = "signature_check",
    srcs = ["signature_check_main.cc"],
    deps = [
        ":signature_check_lib",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:absl_log",
    ],
)

cc_test(
    name = "signature_check_test",
    srcs = ["signature_check_test.cc"],
    deps = [
        ":signature_check_lib",
        ":tflite_builder",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_layout",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc:litert_tensor_buffer_types",
        "//litert/vendors/nvidia:cache_layout",
        "//litert/vendors/nvidia:windows_compat",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)
