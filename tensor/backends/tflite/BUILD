# Copyright 2025 Google LLC.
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

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "arithmetic_tflite",
    srcs = ["arithmetic_tflite.cc"],
    hdrs = ["arithmetic_tflite.h"],
    deps = [
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:arithmetic_graph",
        "//tensor:datatypes",
        "//tensor/internal:graph",
        "//tensor/internal:mixin",
        "//tensor/internal:type_id",
        "//tensor/utils:macros",
        "//tflite/schema:schema_fbs_with_mutable",
        "//tflite/types:half",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:source_location",
    ],
)

cc_test(
    name = "arithmetic_tflite_test",
    srcs = ["arithmetic_tflite_test.cc"],
    deps = [
        ":arithmetic_tflite",
        "//tensor",
        "//tensor:datatypes",
        "//tensor/backends/xnnpack:arithmetic",
        "//tensor/backends/xnnpack:conversion",
        "//tensor/internal:graph",
        "//tensor/utils:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "linked_flat_hash_map",
    hdrs = ["linked_flat_hash_map.h"],
    deps = ["@com_google_absl//absl/container:flat_hash_map"],
)

cc_library(
    name = "tflite_flatbuffer_conversion",
    srcs = ["tflite_flatbuffer_conversion.cc"],
    hdrs = ["tflite_flatbuffer_conversion.h"],
    deps = [
        ":arithmetic_tflite",
        ":linked_flat_hash_map",
        "//tensor",
        "//tensor:arithmetic_graph",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/internal:graph",
        "//tensor/internal:graph_traversal",
        "//tensor/internal:mixin",
        "//tensor/utils:macros",
        "//tflite:framework_stable",
        "//tflite/c:c_api_types",
        "//tflite/core:framework",
        "//tflite/kernels:builtin_ops",
        "//tflite/schema:schema_fbs_with_mutable",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_test(
    name = "tflite_flatbuffer_conversion_test",
    srcs = ["tflite_flatbuffer_conversion_test.cc"],
    deps = [
        ":arithmetic_tflite",
        ":tflite_flatbuffer_conversion",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/testing:numerical_test_suite",
        "//tensor/examples/ops/transformer:transformer_ops",
        "//tensor/internal:graph",
        "//tensor/internal:graph_traversal",
        "//tensor/internal:matchers",
        "//tensor/internal:type_id",
        "//tensor/models/common:transformer_blocks",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "//tflite:framework",
        "//tflite:test_util",
        "//tflite/c:c_api_types",
        "//tflite/c:common",
        "//tflite/core:framework",
        "//tflite/kernels:builtin_ops",
        "//tflite/schema:schema_fbs_with_mutable",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)
