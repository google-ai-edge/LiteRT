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
#
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_public",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
)

cc_library(
    name = "litert_concrete_options_base",
    hdrs = ["litert_concrete_options_base.h"],
    deps = [
        "//litert/c:litert_common",
    ],
)

cc_library(
    name = "litert_arm_vulkan_ml_options",
    hdrs = ["litert_arm_vulkan_ml_options.h"],
    deps = [
        ":litert_concrete_options_base",
        "//litert/c:litert_common",
        "//litert/c/options:litert_arm_vulkan_ml_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_detail",
    ],
)

cc_library(
    name = "litert_cpu_options",
    hdrs = ["litert_cpu_options.h"],
    deps = [
        ":litert_concrete_options_base",
        "//litert/c:litert_common",
        "//litert/c/options:litert_cpu_options",
        "//litert/cc:litert_api_types",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
    ],
)

cc_test(
    name = "litert_cpu_options_test",
    srcs = ["litert_cpu_options_test.cc"],
    deps = [
        ":litert_cpu_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/c/options:litert_cpu_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_opaque_options",
        "//litert/cc/internal:litert_handle",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_compiler_options",
    hdrs = ["litert_compiler_options.h"],
    deps = [
        ":litert_concrete_options_base",
        "//litert/c:litert_common",
        "//litert/c/options:litert_compiler_options",
        "//litert/cc:litert_api_types",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
    ],
)

cc_test(
    name = "litert_compiler_options_test",
    srcs = ["litert_compiler_options_test.cc"],
    deps = [
        ":litert_compiler_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/c/options:litert_compiler_options",
        "//litert/cc:litert_opaque_options",
        "//litert/cc/internal:litert_handle",
        "//litert/test:matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_webnn_options",
    hdrs = ["litert_webnn_options.h"],
    deps = [
        ":litert_concrete_options_base",
        "//litert/c:litert_common",
        "//litert/c/options:litert_webnn_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
    ],
)

cc_test(
    name = "litert_webnn_options_test",
    srcs = ["litert_webnn_options_test.cc"],
    deps = [
        ":litert_webnn_options",
        "//litert/c:litert_common",
        "//litert/c/options:litert_webnn_options",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_gpu_options",
    hdrs = ["litert_gpu_options.h"],
    deps = [
        ":litert_concrete_options_base",
        "//litert/c:litert_common",
        "//litert/c/options:litert_gpu_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
    ],
)

cc_test(
    name = "litert_gpu_options_test",
    srcs = ["litert_gpu_options_test.cc"],
    deps = [
        ":litert_gpu_options",
        "//litert/c:litert_common",
        "//litert/c/options:litert_gpu_options",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_google_tensor_options",
    hdrs = ["litert_google_tensor_options.h"],
    deps = [
        ":litert_concrete_options_base",
        "//litert/c:litert_common",
        "//litert/c/options:litert_google_tensor_options",
        "//litert/c/options:litert_google_tensor_options_type",
        "//litert/cc:litert_api_types",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_detail",
    ],
)

cc_library(
    name = "litert_qualcomm_options",
    hdrs = ["litert_qualcomm_options.h"],
    deps = [
        ":litert_concrete_options_base",
        "//litert/c:litert_common",
        "//litert/c/options:litert_qualcomm_options",
        "//litert/cc:litert_api_types",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
    ],
)

cc_library(
    name = "litert_mediatek_options",
    hdrs = ["litert_mediatek_options.h"],
    deps = [
        ":litert_concrete_options_base",
        "//litert/c:litert_common",
        "//litert/c/options:litert_mediatek_options",
        "//litert/cc:litert_api_types",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_detail",
        "//litert/cc/internal:litert_handle",
    ],
)

cc_library(
    name = "litert_intel_openvino_options",
    hdrs = ["litert_intel_openvino_options.h"],
    deps = [
        ":litert_concrete_options_base",
        "//litert/c:litert_common",
        "//litert/c/options:litert_intel_openvino_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
    ],
)

cc_test(
    name = "litert_intel_openvino_options_test",
    srcs = ["litert_intel_openvino_options_test.cc"],
    deps = [
        ":litert_intel_openvino_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/c/options:litert_intel_openvino_options",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_samsung_options",
    hdrs = ["litert_samsung_options.h"],
    deps = [
        ":litert_concrete_options_base",
        "//litert/c:litert_common",
        "//litert/c/options:litert_samsung_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
    ],
)

cc_library(
    name = "litert_apple_coreai_options",
    hdrs = ["litert_apple_coreai_options.h"],
    deps = [
        ":litert_concrete_options_base",
        "//litert/c:litert_common",
        "//litert/c/options:litert_apple_coreai_options",
        "//litert/cc:litert_api_types",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
    ],
)

cc_test(
    name = "litert_apple_coreai_options_test",
    srcs = ["litert_apple_coreai_options_test.cc"],
    deps = [
        ":litert_apple_coreai_options",
        ":litert_concrete_options_base",
        "//litert/c:litert_common",
        "//litert/c/options:litert_apple_coreai_options",
        "//litert/cc:litert_options",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_runtime_options",
    hdrs = ["litert_runtime_options.h"],
    deps = [
        ":litert_concrete_options_base",
        "//litert/c:litert_common",
        "//litert/c/options:litert_runtime_options",
        "//litert/cc:litert_api_types",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
    ],
)

cc_library(
    name = "litert_weight_streaming_options",
    hdrs = ["litert_weight_streaming_options.h"],
    deps = [
        ":litert_concrete_options_base",
        "//litert/c:litert_common",
        "//litert/c/options:litert_weight_streaming_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
    ],
)

cc_test(
    name = "litert_weight_streaming_options_test",
    srcs = ["litert_weight_streaming_options_test.cc"],
    deps = [
        ":litert_concrete_options_base",
        ":litert_weight_streaming_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/c/options:litert_weight_streaming_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_opaque_options",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_magic_number_options",
    hdrs = ["litert_magic_number_options.h"],
    deps = [
        "//litert/c:litert_environment_options",
        "//litert/cc:litert_common",
        "//litert/cc:litert_expected",
    ],
)

cc_test(
    name = "litert_runtime_options_test",
    srcs = ["litert_runtime_options_test.cc"],
    deps = [
        ":litert_runtime_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/c/options:litert_runtime_options",
        "//litert/cc:litert_opaque_options",
        "//litert/cc/internal:litert_handle",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "darwinn_options",
    srcs = ["darwinn_options.cc"],
    hdrs = ["darwinn_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/c/options:litert_darwinn_device_options",
        "//litert/c/options:litert_darwinn_runtime_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_handle",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_opaque_options",
        "//litert/runtime:litert_darwinn_options",
        "@com_google_absl//absl/strings:string_view",
    ] + select({
        "@org_tensorflow//tensorflow:ios": [
            "//litert/c/options:litert_darwinn_device_options",
            "//litert/c/options:litert_darwinn_runtime_options",
        ],
        "@org_tensorflow//tensorflow:emscripten": [
            "//litert/c/options:litert_darwinn_device_options",
            "//litert/c/options:litert_darwinn_runtime_options",
        ],
        "//conditions:default": [
            "//litert/c:litert_runtime_c_api_shared_lib",
        ],
    }),
)

cc_test(
    name = "darwinn_options_test",
    srcs = ["darwinn_options_test.cc"],
    deps = [
        ":darwinn_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_opaque_options",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

exports_files(glob([
    "*.h",
    "*.cc",
]))

# Files that make up the LiteRT C++ SDK.
#
# lint IfChange(litert_cc_sdk_files)
filegroup(
    name = "litert_cc_sdk_files",
    srcs = [
        "litert_arm_vulkan_ml_options.h",
        "litert_compiler_options.h",
        "litert_concrete_options_base.h",
        "litert_cpu_options.h",
        "litert_google_tensor_options.h",
        "litert_gpu_options.h",
        "litert_intel_openvino_options.h",
        "litert_magic_number_options.h",
        "litert_mediatek_options.h",
        "litert_qualcomm_options.h",
        "litert_runtime_options.h",
        "litert_samsung_options.h",
        "litert_webnn_options.h",
    ],
    visibility = ["//litert/cc_sdk:__pkg__"],
)
# lint ThenChange(litert/cc_sdk/litert_cc_sdk_hdrs.txt, litert/cc_sdk/litert_cc_sdk_srcs.txt)
