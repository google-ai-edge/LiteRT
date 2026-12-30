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
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:litert_internal_users"],
)

cc_library(
    name = "windows_cpu_topology",
    hdrs = ["windows_cpu_topology.h"],
)

cc_library(
    name = "xnnpack_accelerator",
    srcs = ["xnnpack_accelerator.cc"],
    hdrs = ["xnnpack_accelerator.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/c/internal:litert_accelerator_def",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/options:litert_cpu_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/runtime:accelerator",
        "//litert/runtime:litert_cpu_options",
        "//litert/runtime/accelerators:accelerator_implementation_helper",
        "//tflite/c:c_api_types",
        "//tflite/core/c:private_common",
        "//tflite/delegates/xnnpack:xnnpack_delegate",
    ] + select({
        "//litert:windows": [
            ":windows_cpu_topology",
            "@pthreadpool",
        ],
        "//conditions:default": [],
    }),
    alwayslink = 1,  # Keep the symbols in Windows and macOS.
)

cc_test(
    name = "xnnpack_accelerator_test",
    srcs = ["xnnpack_accelerator_test.cc"],
    data = [
        "//litert/test:testdata/simple_model.tflite",
    ],
    target_compatible_with = select({
        "//litert/build_common:litert_disable_cpu": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    deps = [
        ":windows_cpu_topology",
        "//litert/c:litert_common",
        "//litert/c:litert_environment",
        "//litert/c:litert_model",
        "//litert/c:litert_opaque_options_header",
        "//litert/c:litert_options",
        "//litert/c/internal:litert_accelerator",
        "//litert/c/options:litert_cpu_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/options:litert_cpu_options",
        "//litert/runtime:compiled_model",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_model",
        "//tflite:framework",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

# copybara:uncomment_begin(google-only)
# cc_test(
#     name = "moe_delegate_kernel_test",
#     srcs = ["moe_delegate_kernel_test.cc"],
#     deps = [
#         "@com_google_googletest//:gtest",
#         "@com_google_googletest//:gtest_main",
#         "@flatbuffers//:runtime_cc",
#         "//tflite:builtin_ops",
#         "//tflite/c:c_api_types",
#         "//tflite/c:common",
#         "//tflite/delegates/xnnpack:moe_delegate_kernel",
#         "//tflite/delegates/xnnpack:xnnpack_delegate",
#     ],
# )
# copybara:uncomment_end
