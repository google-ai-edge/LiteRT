# Copyright 2024 Google LLC.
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
# Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("//litert/build_common:litert_build_defs.bzl", "litert_bin", "litert_dispatch_api")
load("//litert/build_common:special_rule.bzl", "litert_android_linkopts")
load("//litert/integration_test:litert_device.bzl", "litert_device_test")
load("//litert/integration_test:litert_device_common.bzl", "device_rlocation")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//visibility:private"],
    features = ["-layering_check"],  # buildifier: disable=no-layering-check
)

cc_library(
    name = "context_graph_registry",
    hdrs = ["context_graph_registry.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "context_graph_registry_test",
    srcs = ["context_graph_registry_test.cc"],
    deps = [
        ":context_graph_registry",
        "//litert/c:litert_common",
        "//litert/test:matchers",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_dispatch_api(
    name = "dispatch_api",
    srcs = [
        "dispatch_api.cc",
        "litert_dispatch_device_context.cc",
        "litert_dispatch_invocation_context.cc",
    ],
    hdrs = [
        "litert_dispatch_device_context.h",
        "litert_dispatch_invocation_context.h",
        "registry.h",
    ],
    copts = [
        "-Os",
        "-fno-exceptions",
        "-fno-unwind-tables",
        "-fno-asynchronous-unwind-tables",
        "-ffunction-sections",
        "-fdata-sections",
    ],
    export_litert_only = True,
    features = ["-layering_check"],  # buildifier: disable=no-layering-check
    linkopts = litert_android_linkopts() + [
        "-Wl,-soname=libLiteRtDispatch_Qualcomm.so",
        "-Wl,-lc++abi",  # copybara:comment
    ],
    shared_lib_name = "dispatch_api_so",
    so_name = "libLiteRtDispatch_Qualcomm.so",
    visibility = ["//litert:litert_public"],
    deps = [
        ":context_graph_registry",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_event_header",
        "//litert/c:litert_event_type",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_runtime_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/c/options:litert_qualcomm_options",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/cc/internal:litert_context_wrapper",
        "//litert/cc/internal:litert_options_wrapper",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/qualcomm:common",
        "//litert/vendors/qualcomm:context_binary_info",
        "//litert/vendors/qualcomm:qnn_manager",
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core/backends:backend_factory",
        "//litert/vendors/qualcomm/core/backends:qnn_backend",
        "//litert/vendors/qualcomm/core/utils:miscs",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:tensor_wrapper",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@qairt//:qnn_lib_headers",
    ],
)

litert_bin(
    name = "LiteRtDispatch_Qualcomm",
    srcs = [
        "dispatch_api.cc",
        "litert_dispatch_device_context.cc",
        "litert_dispatch_device_context.h",
        "litert_dispatch_invocation_context.cc",
        "litert_dispatch_invocation_context.h",
        "registry.h",
    ],
    copts = select({
        "//litert/runtime/dispatch:windows_msvc": [
            "/DLITERT_COMPILE_LIBRARY",
            "/wd4018",  # -Wno-sign-compare
        ],
        "//litert/runtime/dispatch:windows_lexan": [
            "-DLITERT_COMPILE_LIBRARY",
            "-Wno-sign-compare",
        ],
        "//conditions:default": [],
    }),
    linkshared = 1,
    linkstatic = 1,
    tags = [
        "nobuilder",
        "notap",
        "windows",
    ],
    target_compatible_with = select({
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    visibility = ["//visibility:public"],
    deps = [
        ":context_graph_registry",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_event_header",
        "//litert/c:litert_event_type",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_runtime_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/c/options:litert_qualcomm_options",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/cc/internal:litert_context_wrapper",
        "//litert/cc/internal:litert_options_wrapper",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/qualcomm:common",
        "//litert/vendors/qualcomm:context_binary_info",
        "//litert/vendors/qualcomm:qnn_manager",
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core/backends:backend_factory",
        "//litert/vendors/qualcomm/core/backends:qnn_backend",
        "//litert/vendors/qualcomm/core/utils:miscs",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:tensor_wrapper",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@qairt//:qnn_lib_headers",
    ],
)

# A test to check if the Dispatch API depends on libLiteRt.so or not.
sh_test(
    name = "qualcomm_dispatch_so_symbol_test",
    srcs = ["//litert/test:litert_c_api_dependency_test.sh"],
    args = [
        "LiteRtDispatchQueryInterface",
        "$(rootpath :dispatch_api_so)",
    ],
    data = [
        ":dispatch_api_so",
    ],
)

litert_device_test(
    name = "dispatch_api_qualcomm_test",
    srcs = [
        "dispatch_api_qualcomm_test.cc",
    ],
    backend_id = "qualcomm",
    data = [
        "//litert/test:testdata/simple_add_uint16_qualcomm.bin",
        "//litert/test:testdata/simple_model.tflite",
        "//litert/test:testdata/simple_model_npu.tflite",
        "//litert/test:testdata/simple_model_qualcomm.bin",
    ],
    exec_args = [
        "--dispatch_library_dir={}".format(device_rlocation("//litert/vendors/qualcomm/dispatch:libLiteRtDispatch_Qualcomm.so", True)),
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_runtime_c_api_shared_lib",
        "//litert/c/internal:litert_runtime_context_testonly",
        "//litert/cc:litert_any",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/core:filesystem_testonly",
        "//litert/test:common",
        "//litert/test:matchers_oss",
        "//litert/test:simple_model_npu",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/qualcomm/core/utils:miscs",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/utils:test_utils",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)
