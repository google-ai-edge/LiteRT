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
    name = "weight_file_range",
    hdrs = ["weight_file_range.h"],
)

cc_library(
    name = "external_weight_loader",
    srcs = ["external_weight_loader_litert.cc"],
    hdrs = [
        "external_weight_loader_litert.h",
    ],
    deps = [
        ":weight_file_range",
        "//litert/c:litert_common",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:scoped_weight_source",
        "//litert/core:environment",
        "//litert/core/model:flatbuffer_to_litert",
        "//tflite:framework",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ] + select({
        "//conditions:default": [],
        # copybara:uncomment_begin(google-only)
        # # WebGPU headers and upload callbacks are only needed on Emscripten when
        # # GPU support is enabled (omitted in cpu_only builds).
        # "//litert/build_common:emscripten_gpu_enabled": [
        # "@com_google_absl//absl/status",
        # "@ml_drift//ml_drift/webgpu:webgpu_headers",
        # ],
        # copybara:uncomment_end
    }),
)

cc_test(
    name = "external_weight_loader_test",
    srcs = ["external_weight_loader_litert_test.cc"],
    deps = [
        ":external_weight_loader",
        ":weight_file_range",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment",  # buildcleaner: keep
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer",
        "//litert/c/internal:litert_runtime_context_testonly",
        "//litert/c/internal:litert_tensor_buffer_registry",
        "//litert/cc/internal:scoped_file",
        "//litert/cc/internal:scoped_weight_source",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//:runtime_cc",
    ],
)
