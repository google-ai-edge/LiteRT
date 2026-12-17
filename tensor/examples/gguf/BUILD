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

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "gguf_header_reader",
    srcs = ["gguf_header_reader.cc"],
    hdrs = ["gguf_header_reader.h"],
    deps = [
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@llama_cpp//:ggml",
    ],
)

cc_test(
    name = "gguf_header_reader_test",
    srcs = ["gguf_header_reader_test.cc"],
    deps = [
        ":gguf_header_reader",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@llama_cpp//:ggml",
    ],
)

cc_library(
    name = "gguf_parser",
    srcs = ["gguf_parser.cc"],
    hdrs = ["gguf_parser.h"],
    deps = [
        ":gguf_header_reader",
        "//tensor/utils:mapped_file",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@llama_cpp//:ggml",
    ],
)

cc_library(
    name = "gguf_loader",
    srcs = ["gguf_loader.cc"],
    hdrs = ["gguf_loader.h"],
    deps = [
        ":gguf_header_reader",
        ":gguf_parser",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/internal:graph",
        "//tensor/internal:type_id",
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
        "@llama_cpp//:ggml",
    ],
)

cc_test(
    name = "gguf_loader_test",
    srcs = ["gguf_loader_test.cc"],
    deps = [
        ":gguf_loader",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/ynnpack:arithmetic",
        "//tensor/runners/ynnpack:runner",
        "//tensor/utils:matchers",
        "//tensor/utils:parallel",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@llama_cpp//:ggml",
    ],
)

cc_test(
    name = "gguf_parser_test",
    srcs = ["gguf_parser_test.cc"],
    deps = [
        ":gguf_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_binary(
    name = "gguf_dump",
    srcs = ["gguf_dump.cc"],
    deps = [
        ":gguf_parser",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/flags:usage",
        "@com_google_absl//absl/strings",
    ],
)
