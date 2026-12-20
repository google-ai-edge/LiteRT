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

# Native (vendor-agnostic) LiteRT compiler transformations, applied by the
# compiler plugin in the transformation phase according to the compiler options.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:litert_internal_users"],
)

cc_library(
    name = "native_transformations",
    srcs = ["native_transformations.cc"],
    hdrs = ["native_transformations.h"],
    deps = [
        ":split_cache_attention_transformation",
        "//litert/c/options:litert_compiler_options",
        "//litert/compiler/plugin:litert_compiler_options",
        "//litert/vendors/c:litert_compiler_plugin",
    ],
)

cc_test(
    name = "native_transformations_test",
    srcs = ["native_transformations_test.cc"],
    deps = [
        ":native_transformations",
        ":split_cache_attention_transformation",
        "//litert/c/options:litert_compiler_options",
        "//litert/compiler/plugin:litert_compiler_options",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "split_cache_attention_transformation",
    srcs = ["split_cache_attention_transformation.cc"],
    hdrs = ["split_cache_attention_transformation.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "split_cache_attention_transformation_test",
    srcs = ["split_cache_attention_transformation_test.cc"],
    deps = [
        ":native_transformations",
        ":split_cache_attention_transformation",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",  # buildcleaner: keep
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/c/options:litert_compiler_options",
        "//litert/cc:litert_buffer_ref",
        "//litert/compiler/cc:litert_builder",
        "//litert/compiler/cc:litert_op_options",
        "//litert/compiler/plugin:litert_compiler_options",
        "//litert/core/model",
        "//litert/core/model:buffer_manager",
        "//litert/core/model:model_load",
        "//litert/core/model:model_serialize",
        "//litert/core/model:shape_inference",
        "//litert/core/util:flatbuffer_tools_testonly",
        "//litert/test:common",
        "//litert/vendors/c:litert_compiler_plugin",
        "//tflite:framework",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)
