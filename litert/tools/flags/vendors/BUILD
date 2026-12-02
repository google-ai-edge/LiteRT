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
load("//litert/build_common:litert_build_defs.bzl", "commandline_flag_copts")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:litert_internal_users"],
)

# QUALCOMM #########################################################################################

cc_library(
    name = "qualcomm_flags",
    srcs = ["qualcomm_flags.cc"],
    hdrs = ["qualcomm_flags.h"],
    copts = commandline_flag_copts() + [
        "-DINCLUDE_QUALCOMM_COMPILE_FLAGS",
        "-DINCLUDE_QUALCOMM_RUNTIME_FLAGS",
    ],
    deps = [
        "//litert/c/options:litert_qualcomm_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/tools/flags:flag_types",
        "//litert/tools/flags:options_parser_registry",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = 1,
)

cc_test(
    name = "qualcomm_flags_test",
    srcs = ["qualcomm_flags_test.cc"],
    copts = [
        "-DINCLUDE_QUALCOMM_COMPILE_FLAGS",
        "-DINCLUDE_QUALCOMM_RUNTIME_FLAGS",
    ],
    deps = [
        ":qualcomm_flags",
        "//litert/c/options:litert_qualcomm_options",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc/options:litert_qualcomm_options",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

# GOOGLE TENSOR ####################################################################################

cc_library(
    name = "google_tensor_flags",
    srcs = ["google_tensor_flags.cc"],
    hdrs = ["google_tensor_flags.h"],
    copts = commandline_flag_copts() + [
        "-DINCLUDE_GOOGLE_TENSOR_COMPILE_FLAGS",
        "-DINCLUDE_GOOGLE_TENSOR_RUNTIME_FLAGS",
    ],
    deps = [
        "//litert/c/options:litert_google_tensor_options_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_google_tensor_options",
        "//litert/tools/flags:options_parser_registry",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = 1,
)

cc_test(
    name = "google_tensor_flags_test",
    srcs = ["google_tensor_flags_test.cc"],
    copts = commandline_flag_copts() + [
        "-DINCLUDE_GOOGLE_TENSOR_COMPILE_FLAGS",
        "-DINCLUDE_GOOGLE_TENSOR_RUNTIME_FLAGS",
    ],
    deps = [
        ":google_tensor_flags",
        "//litert/c/options:litert_google_tensor_options",
        "//litert/c/options:litert_google_tensor_options_type",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc/options:litert_google_tensor_options",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:marshalling",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

# MEDIATEK ####################################################################################

cc_library(
    name = "mediatek_flags",
    srcs = ["mediatek_flags.cc"],
    hdrs = ["mediatek_flags.h"],
    copts = commandline_flag_copts() + [
        "-DINCLUDE_MEDIATEK_COMPILE_FLAGS",
        "-DINCLUDE_MEDIATEK_RUNTIME_FLAGS",
    ],
    deps = [
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_mediatek_options",
        "//litert/tools/flags:options_parser_registry",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = 1,
)

cc_test(
    name = "mediatek_flags_test",
    srcs = ["mediatek_flags_test.cc"],
    copts = [
        "-DINCLUDE_MEDIATEK_COMPILE_FLAGS",
        "-DINCLUDE_MEDIATEK_RUNTIME_FLAGS",
    ],
    deps = [
        ":mediatek_flags",
        "//litert/c/options:litert_mediatek_options",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc/options:litert_mediatek_options",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:marshalling",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

# INTEL OPENVINO ##############################################################################

cc_library(
    name = "intel_openvino_flags",
    srcs = ["intel_openvino_flags.cc"],
    hdrs = ["intel_openvino_flags.h"],
    copts = [
        "-DINCLUDE_INTEL_OPENVINO_COMPILE_FLAGS",
        "-DINCLUDE_INTEL_OPENVINO_RUNTIME_FLAGS",
    ],
    deps = [
        "//litert/c/internal:litert_logging",
        "//litert/c/options:litert_intel_openvino_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/tools/flags:options_parser_registry",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = 1,
)

cc_test(
    name = "intel_openvino_flags_test",
    srcs = ["intel_openvino_flags_test.cc"],
    copts = [
        "-DINCLUDE_INTEL_OPENVINO_COMPILE_FLAGS",
        "-DINCLUDE_INTEL_OPENVINO_RUNTIME_FLAGS",
    ],
    deps = [
        ":intel_openvino_flags",
        "//litert/c/options:litert_intel_openvino_options",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/test:matchers",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:marshalling",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)
# SAMSUNG####################################################################################

cc_library(
    name = "samsung_flags",
    srcs = ["samsung_flags.cc"],
    hdrs = ["samsung_flags.h"],
    copts = commandline_flag_copts() + [
        "-DINCLUDE_SAMSUNG_COMPILE_FLAGS",
        "-DINCLUDE_SAMSUNG_RUNTIME_FLAGS",
    ],
    deps = [
        "//litert/c/options:litert_samsung_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_samsung_options",
        "//litert/tools/flags:options_parser_registry",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = 1,
)

# ARM VULKAN ML ###############################################################################

cc_library(
    name = "arm_vulkan_ml_flags",
    srcs = ["arm_vulkan_ml_flags.cc"],
    hdrs = ["arm_vulkan_ml_flags.h"],
    copts = commandline_flag_copts(),
    deps = [
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_arm_vulkan_ml_options",
        "//litert/tools/flags:options_parser_registry",
        "@com_google_absl//absl/flags:flag",
    ],
    alwayslink = 1,
)

cc_test(
    name = "arm_vulkan_ml_flags_test",
    srcs = ["arm_vulkan_ml_flags_test.cc"],
    deps = [
        ":arm_vulkan_ml_flags",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_arm_vulkan_ml_options",
        "//litert/test:matchers",
        "//litert/tools/flags:options_parser_registry",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:reflection",
        "@com_google_googletest//:gtest_main",
    ],
)

# APPLE COREAI ################################################################################

cc_library(
    name = "apple_coreai_flags",
    srcs = ["apple_coreai_flags.cc"],
    hdrs = ["apple_coreai_flags.h"],
    copts = commandline_flag_copts(),
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_internal_users",
        # copybara:uncomment_end_and_comment_begin
        # LiteRT-LM, a separate repository in open source, depends on it.
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_apple_coreai_options",
        "//litert/tools/flags:options_parser_registry",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = 1,
)

cc_test(
    name = "apple_coreai_flags_test",
    srcs = ["apple_coreai_flags_test.cc"],
    deps = [
        ":apple_coreai_flags",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_apple_coreai_options",
        "//litert/test:matchers",
        "//litert/tools/flags:options_parser_registry",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:marshalling",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)
