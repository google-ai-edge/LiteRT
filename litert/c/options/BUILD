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
        # "//litert:litert_c_users",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
)

cc_library(
    name = "litert_arm_vulkan_ml_options",
    srcs = ["litert_arm_vulkan_ml_options.cc"],
    hdrs = ["litert_arm_vulkan_ml_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_options_encoder",
        "//litert/c/internal:litert_options_helper",
        "//litert/c/internal:litert_toml_parser",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "litert_arm_vulkan_ml_options_test",
    srcs = ["litert_arm_vulkan_ml_options_test.cc"],
    deps = [
        ":litert_arm_vulkan_ml_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/cc/options:litert_arm_vulkan_ml_options",
        "//litert/test:matchers",
        "@com_google_absl//absl/cleanup",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_cpu_options",
    srcs = ["litert_cpu_options.cc"],
    hdrs = ["litert_cpu_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_options_encoder",
        "//litert/c/internal:litert_options_helper",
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
        "//litert/test:matchers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_compiler_options",
    srcs = ["litert_compiler_options.cc"],
    hdrs = ["litert_compiler_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_options_encoder",
        "//litert/c/internal:litert_options_helper",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "litert_compiler_options_test",
    srcs = ["litert_compiler_options_test.cc"],
    deps = [
        ":litert_compiler_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/test:matchers",
        "@com_google_absl//absl/cleanup",
        "@com_google_googletest//:gtest_main",
    ],
)

# QUALCOMM #########################################################################################

cc_library(
    name = "litert_qualcomm_options",
    srcs = ["litert_qualcomm_options.cc"],
    hdrs = ["litert_qualcomm_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_options_encoder",
        "//litert/c/internal:litert_options_helper",
        "//litert/c/internal:litert_toml_parser",
        "//litert/cc:litert_common",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "litert_qualcomm_options_test",
    srcs = ["litert_qualcomm_options_test.cc"],
    deps = [
        ":litert_qualcomm_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

# GOOGLE TENSOR ####################################################################################

cc_library(
    name = "litert_google_tensor_options",
    srcs = ["litert_google_tensor_options.cc"],
    hdrs = ["litert_google_tensor_options.h"],
    defines = select({
        "//litert:build_for_3p": ["BUILD_FOR_3P"],
        "//conditions:default": [],
    }),
    deps = [
        ":litert_google_tensor_options_type",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_options_encoder",
        "//litert/c/internal:litert_options_helper",
        "//litert/c/internal:litert_toml_parser",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "litert_google_tensor_options_test",
    srcs = ["litert_google_tensor_options_test.cc"],
    deps = [
        ":litert_google_tensor_options",
        ":litert_google_tensor_options_type",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/cc/options:litert_google_tensor_options",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

# MEDIATEK ####################################################################################

cc_library(
    name = "litert_mediatek_options",
    srcs = ["litert_mediatek_options.cc"],
    hdrs = ["litert_mediatek_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_options_encoder",
        "//litert/c/internal:litert_options_helper",
        "//litert/c/internal:litert_toml_parser",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings:string_view",
    ],
)

# INTEL OPENVINO ##############################################################################

cc_library(
    name = "litert_intel_openvino_options",
    srcs = ["litert_intel_openvino_options.cc"],
    hdrs = ["litert_intel_openvino_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_options_encoder",
        "//litert/c/internal:litert_options_helper",
        "//litert/c/internal:litert_toml_parser",
        "//litert/cc:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "litert_intel_openvino_options_test",
    srcs = ["litert_intel_openvino_options_test.cc"],
    deps = [
        ":litert_intel_openvino_options",
        "//litert/c:litert_common",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

# SAMSUNG ######################################################################################

cc_library(
    name = "litert_samsung_options",
    srcs = ["litert_samsung_options.cc"],
    hdrs = ["litert_samsung_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_options_encoder",
        "//litert/c/internal:litert_options_helper",
        "//litert/c/internal:litert_toml_parser",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "litert_samsung_options_test",
    srcs = ["litert_samsung_options_test.cc"],
    deps = [
        ":litert_samsung_options",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

# APPLE COREAI #################################################################################

cc_library(
    name = "litert_apple_coreai_options",
    srcs = ["litert_apple_coreai_options.cc"],
    hdrs = ["litert_apple_coreai_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_options_encoder",
        "//litert/c/internal:litert_options_helper",
        "//litert/c/internal:litert_toml_parser",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "litert_apple_coreai_options_test",
    srcs = ["litert_apple_coreai_options_test.cc"],
    deps = [
        ":litert_apple_coreai_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

config_setting(
    name = "litert_gpu_use_ir_model_true",
    define_values = {"litert_gpu_use_ir_model": "true"},
    visibility = ["//visibility:private"],
)

config_setting(
    name = "litert_gpu_use_ir_model_false",
    define_values = {"litert_gpu_use_ir_model": "false"},
    visibility = ["//visibility:private"],
)

cc_library(
    name = "litert_gpu_options",
    srcs = ["litert_gpu_options.cc"],
    hdrs = ["litert_gpu_options.h"],
    defines = select({
        ":litert_gpu_use_ir_model_true": ["LITERT_GPU_USE_IR_MODEL=true"],
        ":litert_gpu_use_ir_model_false": ["LITERT_GPU_USE_IR_MODEL=false"],
        "//conditions:default": [],
    }),
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_options_encoder",
        "//litert/c/internal:litert_options_helper",
        "//litert/c/internal:litert_toml_parser",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "litert_webnn_options",
    srcs = ["litert_webnn_options.cc"],
    hdrs = ["litert_webnn_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_options_encoder",
        "//litert/c/internal:litert_options_helper",
        "//litert/c/internal:litert_toml_parser",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "litert_webnn_options_test",
    srcs = ["litert_webnn_options_test.cc"],
    deps = [
        ":litert_webnn_options",
        "//litert/c:litert_common",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_runtime_options",
    srcs = ["litert_runtime_options.cc"],
    hdrs = ["litert_runtime_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_options_encoder",
        "//litert/c/internal:litert_options_helper",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/container:flat_hash_set",
    ],
)

cc_library(
    name = "litert_weight_streaming_options",
    srcs = ["litert_weight_streaming_options.cc"],
    hdrs = ["litert_weight_streaming_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_options_encoder",
        "//litert/c/internal:litert_options_helper",
        "//litert/c/internal:litert_toml_parser",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "litert_weight_streaming_options_test",
    srcs = ["litert_weight_streaming_options_test.cc"],
    deps = [
        ":litert_weight_streaming_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

# copybara:uncomment_begin(google-only)
# cc_library(
#     name = "litert_fabric_options",
#     srcs = ["fabric/litert_fabric_options.cc"],
#     hdrs = ["fabric/litert_fabric_options.h"],
#     deps = [
#         "//litert/c:litert_common",
#         "//litert/c:litert_opaque_options",
#         "//litert/cc:litert_macros",
#         "//litert/runtime:litert_fabric_options",
#     ],
# )
# copybara:uncomment_end

cc_library(
    name = "litert_google_tensor_options_type",
    hdrs = ["litert_google_tensor_options_type.h"],
)

cc_test(
    name = "litert_runtime_options_test",
    srcs = ["litert_runtime_options_test.cc"],
    tags = ["no_oss"],  # TOML is not available in OSS yet.
    deps = [
        ":litert_runtime_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/runtime:litert_runtime_options",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@tomlplusplus",
    ],
)

cc_test(
    name = "litert_mediatek_options_test",
    srcs = ["litert_mediatek_options_test.cc"],
    deps = [
        ":litert_mediatek_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/cc/options:litert_mediatek_options",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "litert_gpu_options_test",
    srcs = ["litert_gpu_options_test.cc"],
    deps = [
        ":litert_gpu_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

# DARWINN ##########################################################################################

cc_library(
    name = "litert_darwinn_device_options",
    srcs = ["litert_darwinn_device_options.cc"],
    hdrs = ["litert_darwinn_device_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/runtime:litert_darwinn_options",
    ],
)

cc_library(
    name = "litert_darwinn_runtime_options",
    srcs = ["litert_darwinn_runtime_options.cc"],
    hdrs = ["litert_darwinn_runtime_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/runtime:litert_darwinn_options",
    ],
)

filegroup(
    name = "options_headers",
    srcs = glob(["litert_*.h"]),
    visibility = ["//litert/c:__pkg__"],
)

exports_files(glob(["litert_*.h"]))

# Files that make up the LiteRT C++ SDK.
#
# lint IfChange(litert_cc_sdk_files)
filegroup(
    name = "litert_cc_sdk_files",
    srcs = [
        "litert_arm_vulkan_ml_options.cc",
        "litert_arm_vulkan_ml_options.h",
        "litert_compiler_options.cc",
        "litert_compiler_options.h",
        "litert_cpu_options.cc",
        "litert_cpu_options.h",
        "litert_google_tensor_options.cc",
        "litert_google_tensor_options.h",
        "litert_google_tensor_options_type.h",
        "litert_gpu_options.cc",
        "litert_gpu_options.h",
        "litert_intel_openvino_options.cc",
        "litert_intel_openvino_options.h",
        "litert_mediatek_options.cc",
        "litert_mediatek_options.h",
        "litert_qualcomm_options.cc",
        "litert_qualcomm_options.h",
        "litert_runtime_options.cc",
        "litert_runtime_options.h",
        "litert_samsung_options.cc",
        "litert_samsung_options.h",
        "litert_webnn_options.cc",
        "litert_webnn_options.h",
    ],
    visibility = ["//litert/cc_sdk:__pkg__"],
)
# lint ThenChange(litert/cc_sdk/litert_cc_sdk_hdrs.txt, litert/cc_sdk/litert_cc_sdk_srcs.txt)
