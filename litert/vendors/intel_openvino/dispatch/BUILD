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

load("@bazel_skylib//rules:common_settings.bzl", "bool_flag")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("//litert/build_common:litert_build_defs.bzl", "litert_bin", "litert_dynamic_lib", "litert_lib")
load("//litert/build_common:special_rule.bzl", "litert_android_linkopts")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:litert_internal_users"],
)

# Reporting inference to the NPU HAL through libnpu_hal_hook.so and applying the
# NPU HAL-resolved model priority. On by default. Build with
# `--//litert/vendors/intel_openvino/dispatch:enable_npu_hal=false` for a
# dispatch library that never loads or calls the hook, e.g. one that is used
# behind a service that does the scheduling itself.
bool_flag(
    name = "enable_npu_hal",
    build_setting_default = True,
)

config_setting(
    name = "npu_hal_disabled",
    flag_values = {":enable_npu_hal": "False"},
)

NPU_HAL_COPTS = select({
    ":npu_hal_disabled": ["-DLITERT_INTEL_OPENVINO_DISABLE_NPU_HAL"],
    "//conditions:default": [],
})

# MSVC-style compilers (cl.exe, clang-cl) enable C++ exceptions with /EHsc;
# -fexceptions is not an MSVC flag.
_EXCEPTIONS_COPTS = select({
    "//litert/runtime/dispatch:windows_msvc": ["/EHsc"],
    "//conditions:default": ["-fexceptions"],
})

litert_dynamic_lib(
    name = "dispatch_api",
    srcs = [
        "device_context.cc",
        "dispatch_api.cc",
        "invocation_context.cc",
        "npu_kv_cache_policy.cc",
        "openvino_shared_core.cc",
        "openvino_tensor_buffer.cc",
        "weight_bank_runtime.cc",
    ] + select({
        "@platforms//os:windows": ["mapped_pages_win.cc"],
        "//conditions:default": ["mapped_pages_linux.cc"],
    }),
    hdrs = [
        "device_context.h",
        "invocation_context.h",
        "mapped_pages.h",
        "npu_hal_wrapper.h",
        "npu_kv_cache_policy.h",
        "openvino_shared_core.h",
        "openvino_tensor_buffer.h",
        "weight_bank_runtime.h",
    ],
    copts = [
        "-Os",
        "-fexceptions",
        "-fno-unwind-tables",
        "-fno-asynchronous-unwind-tables",
        "-ffunction-sections",
        "-fdata-sections",
    ] + select({
        "//litert/runtime/dispatch:windows_msvc": [
            "/DLITERT_COMPILE_LIBRARY",
            "/wd4018",  # -Wno-sign-compare
        ],
        "//litert/runtime/dispatch:windows_lexan": [
            "-DLITERT_COMPILE_LIBRARY",
            "-Wno-sign-compare",
        ],
        "//conditions:default": [],
    }) + NPU_HAL_COPTS,
    export_litert_only = True,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    linkopts = litert_android_linkopts() + [
        "-Wl,-soname=libLiteRtDispatch_IntelOpenvino.so",
    ] + select({
        "//litert:android": ["-Wl,-lc++abi"],
        "//conditions:default": [],
    }),
    shared_lib_name = "dispatch_api_so",
    so_name = "libLiteRtDispatch_IntelOpenvino.so",
    visibility = [
        "//ci/tools/python/wheel:__subpackages__",
        "//litert:__subpackages__",
    ],
    deps = [
        ":litert_dispatch_api",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_header",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_header",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_runtime_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/c/options:litert_intel_openvino_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/cc/internal:litert_context_wrapper",
        "//litert/cc/internal:litert_options_wrapper",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/intel_openvino:bytecode_header",
        "//litert/vendors/intel_openvino:hfa_history",
        "//litert/vendors/intel_openvino:openvino_version_info",
        "//litert/vendors/intel_openvino:ov_utils",
        "//litert/vendors/intel_openvino/compiler:global_graph",
        "//tflite/converter:allocation",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@intel_openvino//:openvino",
    ],
)

litert_bin(
    name = "LiteRtDispatch_IntelOpenvino",
    srcs = [
        "device_context.cc",
        "dispatch_api.cc",
        "invocation_context.cc",
        "npu_kv_cache_policy.cc",
        "openvino_shared_core.cc",
        "openvino_tensor_buffer.cc",
        "weight_bank_runtime.cc",
    ] + select({
        "@platforms//os:windows": ["mapped_pages_win.cc"],
        "//conditions:default": ["mapped_pages_linux.cc"],
    }),
    copts = _EXCEPTIONS_COPTS + select({
        "//litert/runtime/dispatch:windows_msvc": [
            "/DLITERT_COMPILE_LIBRARY",
            "/wd4018",  # -Wno-sign-compare
        ],
        "//litert/runtime/dispatch:windows_lexan": [
            "-DLITERT_COMPILE_LIBRARY",
            "-Wno-sign-compare",
        ],
        "//conditions:default": [],
    }) + NPU_HAL_COPTS,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    linkopts = litert_android_linkopts(),
    linkshared = 1,
    tags = [
        "nobuilder",
        "notap",
        "windows",
    ],
    visibility = ["//visibility:public"],  # Allows LiteRT-LM packaging.
    deps = [
        ":litert_dispatch_api",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_header",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_header",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_runtime_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/c/options:litert_intel_openvino_options",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/cc/internal:litert_context_wrapper",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_opaque_options_wrapper",
        "//litert/cc/internal:litert_options_wrapper",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/intel_openvino:bytecode_header",
        "//litert/vendors/intel_openvino:hfa_history",
        "//litert/vendors/intel_openvino:openvino_version_info",
        "//litert/vendors/intel_openvino:ov_utils",
        "//litert/vendors/intel_openvino/compiler:global_graph",
        "//tflite/converter:allocation",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@intel_openvino//:openvino",
    ],
)

alias(
    name = "LiteRtDispatch",
    actual = ":LiteRtDispatch_IntelOpenvino",
    visibility = ["//visibility:public"],
)

litert_lib(
    name = "litert_dispatch_api",
    hdrs = [
        "device_context.h",
        "invocation_context.h",
        "mapped_pages.h",
        "npu_hal_wrapper.h",
        "npu_kv_cache_policy.h",
        "openvino_shared_core.h",
        "openvino_tensor_buffer.h",
        "weight_bank_runtime.h",
    ],
    copts = _EXCEPTIONS_COPTS,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_header",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/intel_openvino:bytecode_header",
        "//litert/vendors/intel_openvino:hfa_history",
        "//litert/vendors/intel_openvino:ov_utils",
        "//litert/vendors/intel_openvino/compiler:global_graph",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/synchronization",
        "@intel_openvino//:openvino",
    ],
)

#Test targets for Openvino Dispatch
cc_test(
    name = "dispatch_api_openvino_test",
    srcs = [
        "dispatch_api_openvino_test.cc",
    ],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    #TODO:Uncomment this when NPU bin test data file is added in follow-up PR
    #data = [
    #    "//litert/test:testdata/ov_model_add1d_FP32.blob",
    #],
    linkopts = litert_android_linkopts() + select({
        "//litert:windows": ["/FORCE:MULTIPLE"],
        "//conditions:default": [],
    }),
    linkstatic = 1,
    tags = [
        "manual",
        "no-remote-exec",
        "no_oss",
        "notap",
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_runtime_c_api_shared_lib",
        "//litert/c/internal:litert_runtime_context_testonly",
        "//litert/cc:litert_any",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/core:filesystem_testonly",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_model_npu",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# Host-only: wraps existing memory as OpenVINO tensors, no NPU needed.
cc_test(
    name = "openvino_tensor_buffer_test",
    srcs = ["openvino_tensor_buffer_test.cc"],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    # Like dispatch_api_openvino_test, the OSS CI doesn't provide OpenVINO.
    tags = ["no_oss"],
    deps = [
        ":dispatch_api",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_header",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_layout",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_googletest//:gtest_main",
        "@intel_openvino//:openvino",
    ],
)

# Host-only: the NPU weight bank's handle provider and staging against a temp
# file standing in for the model; no NPU needed.
cc_test(
    name = "weight_bank_runtime_test",
    srcs = ["weight_bank_runtime_test.cc"],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    # Like dispatch_api_openvino_test, the OSS CI doesn't provide OpenVINO.
    tags = ["no_oss"],
    deps = [
        ":dispatch_api",
        "@com_google_googletest//:gtest_main",
        "@intel_openvino//:openvino",
    ],
)

sh_test(
    name = "intel_openvino_dispatch_so_symbol_test",
    srcs = ["//litert/test:litert_c_api_dependency_test.sh"],
    args = [
        "LiteRtDispatchQueryInterface",
        "$(rootpath :dispatch_api_so)",
    ],
    data = [
        ":dispatch_api_so",
    ],
)
