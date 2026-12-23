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

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//litert/build_common:litert_build_defs.bzl", "litert_dynamic_lib")

package(
    default_visibility = ["//litert:__subpackages__"],
)

# MIGraphX and ROCm only exist on Linux and Android, and the HAL uses dlopen/mkstemps.
_LINUX_OR_ANDROID = select({
    "@platforms//os:android": [],
    "@platforms//os:linux": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

cc_library(
    name = "amd_common",
    hdrs = ["amd_common.h"],
    deps = [
        ":amd_bytecode",
        "//litert/c:litert_model_types",
        "//litert/c/internal:litert_logging",
    ],
)

cc_library(
    name = "amd_bytecode",
    srcs = ["amd_bytecode.cc"],
    hdrs = ["amd_bytecode.h"],
)

cc_test(
    name = "amd_bytecode_test",
    srcs = ["amd_bytecode_test.cc"],
    deps = [
        ":amd_bytecode",
        "@com_google_googletest//:gtest_main",
    ],
)

# MIGraphX is loaded with dlopen, so this does not link ROCm.
cc_library(
    name = "migraphx_api",
    srcs = [
        "amd_custom_op_util.cc",
        "amd_int4_gemv_op.cc",
        "amd_kv_ops.cc",
        "migraphx_api.cc",
    ],
    hdrs = [
        "amd_custom_op_util.h",
        "amd_int4_gemv_op.h",
        "amd_kv_ops.h",
        "migraphx_api.h",
    ],
    linkopts = ["-ldl"],
    target_compatible_with = _LINUX_OR_ANDROID,
    deps = [
        ":amd_common",
        "//litert/c:litert_model_types",
    ],
)

cc_library(
    name = "amd_lowering",
    srcs = ["compiler/amd_lowering.cc"],
    hdrs = ["compiler/amd_lowering.h"],
    target_compatible_with = _LINUX_OR_ANDROID,
    deps = [
        ":amd_common",
        ":migraphx_api",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_compiler_context_header",
    ],
)

litert_dynamic_lib(
    name = "amd_dispatch_lib",
    srcs = ["dispatch/dispatch_api.cc"],
    hdrs = ["//litert/vendors/c:litert_dispatch.h"],
    export_litert_only = True,
    linkopts = ["-Wl,-rpath,$$ORIGIN"],
    linkstatic = 1,
    shared_lib_name = "amd_dispatch_so",
    so_name = "libLiteRtDispatch_AMD.so",
    target_compatible_with = _LINUX_OR_ANDROID,
    visibility = ["//litert:litert_public"],
    deps = [
        ":amd_bytecode",
        ":amd_common",
        ":migraphx_api",
        "//litert/c:litert_common",
        "//litert/c:litert_metrics_header",
        "//litert/c:litert_model_types",
        "//litert/c:litert_profiler_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_runtime_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_absl//absl/strings:string_view",
    ],
)

litert_dynamic_lib(
    name = "amd_compiler_plugin_lib",
    srcs = ["compiler/compiler_plugin.cc"],
    hdrs = ["//litert/vendors/c:litert_compiler_plugin.h"],
    export_litert_only = True,
    linkopts = ["-Wl,-rpath,$$ORIGIN"],
    linkstatic = 1,
    shared_lib_name = "amd_compiler_plugin_so",
    so_name = "libLiteRtCompilerPlugin_AMD.so",
    target_compatible_with = _LINUX_OR_ANDROID,
    visibility = ["//litert:litert_public"],
    deps = [
        ":amd_bytecode",
        ":amd_common",
        ":amd_lowering",
        ":migraphx_api",
        "//litert/c:litert_builder_header",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_compiler_context",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "@com_google_absl//absl/strings:string_view",
    ],
)
