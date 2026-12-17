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
# ==============================================================================

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "gemma4_config",
    srcs = ["gemma4_config.cc"],
    hdrs = ["gemma4_config.h"],
    deps = [
        "//tensor/examples/utils:minijson",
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
    deps = [
        ":gemma4_config",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "test_backends",
    testonly = True,
    hdrs = ["test_backends.h"],
    deps = [
        "//tensor",
        "//tensor/backends/xnnpack:arithmetic",
        "//tensor/backends/xnnpack:conversion",
        "//tensor/runners/xnnpack:runner",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "gemma4_graph",
    hdrs = ["gemma4_graph.h"],
    deps = [
        ":gemma4_config",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/examples/ops/transformer:transformer_block",
        "//tensor/examples/ops/transformer:transformer_ops",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:graph",
        "//tensor/utils:macros",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "gemma4_graph_test",
    srcs = ["gemma4_graph_test.cc"],
    deps = [
        ":gemma4_config",
        ":gemma4_graph",
        ":gemma4_weights",
        ":test_backends",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/xnnpack:arithmetic",
        "//tensor/examples/ops/transformer:transformer_ops_xnnpack",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/runners/xnnpack:runner",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "//tflite/delegates/xnnpack:weight_cache",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "gemma4_weights",
    srcs = ["gemma4_weights.cc"],
    hdrs = ["gemma4_weights.h"],
    deps = [
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:perfetto_session",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/utils:macros",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@perfetto//:libperfetto_client_experimental",
    ],
)

cc_test(
    name = "gemma4_weights_test",
    srcs = ["gemma4_weights_test.cc"],
    deps = [
        ":gemma4_config",
        ":gemma4_weights",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:safetensor_loader",
        "//tensor/examples/utils:safetensor_test_util",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "host_kv_cache",
    srcs = ["host_kv_cache.cc"],
    hdrs = ["host_kv_cache.h"],
    deps = [
        "//tensor/examples/utils:ring_buffer",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "host_kv_cache_test",
    srcs = ["host_kv_cache_test.cc"],
    deps = [
        ":host_kv_cache",
        "//tensor/examples/utils:ring_buffer",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "gemma4_sampler",
    srcs = ["gemma4_sampler.cc"],
    hdrs = ["gemma4_sampler.h"],
    deps = [
        "//tensor/utils:macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "gemma4_sampler_test",
    srcs = ["gemma4_sampler_test.cc"],
    deps = [
        ":gemma4_sampler",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "gemma4_tokenizer",
    srcs = ["gemma4_tokenizer.cc"],
    hdrs = ["gemma4_tokenizer.h"],
    # copybara:uncomment defines = ["LITERT_GEMMA4_WITH_TOKENIZERS_CPP"],
    deps = [
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        # copybara:uncomment "@com_github_nlohmann_json//:json",
        "//tensor/examples/gemma3:tokenizer",
        "//tensor/utils:macros",
        # copybara:uncomment "@tokenizers_cpp//:huggingface_tokenizer",
    ],
)

cc_test(
    name = "gemma4_tokenizer_test",
    srcs = ["gemma4_tokenizer_test.cc"],
    deps = [
        ":gemma4_tokenizer",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@sentencepiece//:sentencepiece_model_cc_proto",
    ],
)

cc_library(
    name = "gemma4_runtime",
    srcs = ["gemma4_runtime.cc"],
    hdrs = ["gemma4_runtime.h"],
    deps = [
        ":gemma4_config",
        ":gemma4_graph",
        ":gemma4_sampler",
        ":gemma4_tokenizer",
        ":gemma4_weights",
        ":host_kv_cache",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/gemma3:util",
        "//tensor/examples/gemma4/helpers:quantized_embedding",
        "//tensor/examples/gemma4/helpers:rope",
        "//tensor/examples/utils:perfetto_session",
        "//tensor/examples/utils:safetensor_loader",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:graph",
        "//tensor/runners/common_nnpack:runner",
        "//tensor/utils:macros",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@perfetto//:libperfetto_client_experimental",
    ],
)

cc_test(
    name = "gemma4_runtime_test",
    srcs = ["gemma4_runtime_test.cc"],
    deps = [
        ":gemma4_config",
        ":gemma4_graph",
        ":gemma4_runtime",
        ":gemma4_sampler",
        ":gemma4_tokenizer",
        ":gemma4_weights",
        ":host_kv_cache",
        ":test_backends",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/xnnpack:arithmetic",
        "//tensor/examples/gemma3:util",
        "//tensor/examples/gemma4/helpers:quantized_embedding",
        "//tensor/examples/ops/transformer:transformer_ops_xnnpack",
        "//tensor/examples/utils:safetensor_loader",
        "//tensor/examples/utils:safetensor_test_util",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/runners/xnnpack:runner",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@sentencepiece//:sentencepiece_model_cc_proto",
    ],
)

cc_library(
    name = "xnnpack_weight_cache",
    srcs = ["xnnpack_weight_cache.cc"],
    hdrs = ["xnnpack_weight_cache.h"],
    deps = [
        "//tensor",
        "//tensor:buffer",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/utils:macros",
        "//tflite/delegates/xnnpack:file_util",
        "//tflite/delegates/xnnpack:weight_cache",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "xnnpack_weight_cache_test",
    srcs = ["xnnpack_weight_cache_test.cc"],
    deps = [
        ":xnnpack_weight_cache",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/utils:matchers",
        "//tflite/delegates/xnnpack:weight_cache",
        "@XNNPACK",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_binary(
    name = "gemma4_xnnpack_main",
    srcs = ["xnnpack_main.cc"],
    deps = [
        ":gemma4_config",
        ":gemma4_runtime",
        ":xnnpack_weight_cache",
        "//tensor/backends/xnnpack:arithmetic",
        "//tensor/examples/gemma3:util",
        "//tensor/examples/ops/transformer:transformer_ops_xnnpack",
        "//tensor/examples/utils:initialization",
        "//tensor/examples/utils:perfetto_session",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/runners/xnnpack:runner",
        "//tensor/utils:macros",
        "//tflite/delegates/xnnpack:weight_cache",
        "@XNNPACK",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
        "@perfetto//:libperfetto_client_experimental",
    ],
)

# copybara:uncomment_begin(google-only)
# # Benchmarks the Gemma 4 building blocks on XNNPACK.
# #
# # Run it in opt mode with `--benchmark_filter=...` to select the cases.
# cc_binary(
#     name = "building_blocks_benchmark",
#     srcs = ["building_blocks_benchmark.cc"],
#     deps = [
#         ":gemma4_config",
#         ":gemma4_graph",
#         "@XNNPACK",
#         "@com_google_absl//absl/container:flat_hash_map",
#         "@com_google_absl//absl/flags:flag",
#         "@com_google_absl//absl/log:absl_check",
#         "@com_google_absl//absl/log:absl_log",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:statusor",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/time",
#         "@com_google_absl//absl/types:span",
#         "//third_party/benchmark",
#         "//tensor",
#         "//tensor:arithmetic",
#         "//tensor:buffer",
#         "//tensor:datatypes",
#         "//tensor/backends/common_nnpack:graph",
#         "//tensor/backends/xnnpack:arithmetic",
#         "//tensor/examples/ops/transformer:transformer_block",
#         "//tensor/examples/ops/transformer:transformer_ops",
#         "//tensor/examples/ops/transformer:transformer_ops_xnnpack",
#         "//tensor/examples/utils:initialization",
#         "//tensor/examples/utils:tensor_mapping",
#         "//tensor/runners/common_nnpack:runner",
#         "//tensor/runners/xnnpack:runner",
#         "//tensor/utils:macros",
#     ],
# )
# copybara:uncomment_end
