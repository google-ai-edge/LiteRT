# Copyright (C) 2026 Samsung Electronics Co. LTD.
# SPDX-License-Identifier: Apache-2.0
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
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("//litert/build_common:litert_build_defs.bzl", "litert_dynamic_lib")
load("//litert/build_common:special_rule.bzl", "litert_android_linkopts")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//visibility:private"],
)

cc_library(
    name = "dispatch_api_cc",
    srcs = [
        "enn_manager.cc",
        "litert_dispatch_device_context.cc",
        "litert_dispatch_invocation_context.cc",
        "litert_weight_binary_manager.cc",
    ],
    hdrs = [
        "enn_manager.h",
        "enn_type.h",
        "litert_dispatch_device_context.h",
        "litert_dispatch_invocation_context.h",
        "litert_weight_binary_manager.h",
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_header",
        "//litert/c:litert_tensor_buffer_header",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/cc/internal:litert_shared_library",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/samsung/schema:litert_samsung_header",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

litert_dynamic_lib(
    name = "dispatch_api",
    srcs = ["dispatch_api.cc"],
    copts = [
        "-Os",
        "-fno-exceptions",
        "-fno-unwind-tables",
        "-fno-asynchronous-unwind-tables",
        "-ffunction-sections",
        "-fdata-sections",
    ],
    export_litert_only = True,
    linkopts = litert_android_linkopts() + [
        "-Wl,-soname=libLiteRtDispatch_Samsung.so",
    ] + select({
        "//litert:android": ["-Wl,-lc++abi"],
        "//conditions:default": [],
    }),
    shared_lib_name = "dispatch_api_so",
    so_name = "libLiteRtDispatch_Samsung.so",
    visibility = ["//litert:litert_public"],
    deps = [
        ":dispatch_api_cc",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_model_types",
        "//litert/c:litert_opaque_options_header",
        "//litert/c:litert_options_header",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_runtime_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

sh_test(
    name = "samsung_dispatch_so_symbol_test",
    srcs = ["//litert/test:litert_c_api_dependency_test.sh"],
    args = [
        "LiteRtDispatchQueryInterface",
        "$(rootpath :dispatch_api_so)",
    ],
    data = [
        ":dispatch_api_so",
    ],
)

cc_test(
    name = "litert_dispatch_invocation_context_test",
    size = "small",
    srcs = ["litert_dispatch_invocation_context_test.cc"],
    # Samsung dispatch uses POSIX APIs (<unistd.h>).
    target_compatible_with = select({
        "//litert:android": [],
        "//litert:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":dispatch_api_cc",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/test:matchers",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_googletest//:gtest_main",
    ],
)
