# Copyright 2026 Amlogic, Inc.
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

load(
    "//litert/build_common:litert_build_defs.bzl",
    "litert_dispatch_api",
    "litert_test",
)
load("//litert/build_common:special_rule.bzl", "litert_android_linkopts")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//visibility:private"],
)

litert_dispatch_api(
    name = "dispatch_api",
    tags = ["manual"],  # Needs @aml_npu_nn_runtime headers; see core/BUILD.
    srcs = [
        "amlogic_tensor_buffer.cc",
        "dispatch_api.cc",
        "litert_dispatch_device_context.cc",
        "litert_dispatch_invocation_context.cc",
    ],
    hdrs = [
        "amlogic_tensor_buffer.h",
        "litert_dispatch_device_context.h",
        "litert_dispatch_invocation_context.h",
        "registry.h",
    ],
    export_litert_only = True,
    linkopts = litert_android_linkopts() + [
        "-Wl,-soname=libLiteRtDispatch_Amlogic.so",
        "-Wl,-rpath,$$ORIGIN",
        "-ldl",
    ],
    shared_lib_name = "dispatch_api_so",
    so_name = "libLiteRtDispatch_Amlogic.so",
    visibility = ["//litert:__subpackages__"],
    deps = [
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_header",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_model_header",
        "//litert/c:litert_options_header",
        "//litert/c:litert_tensor_buffer_header",
        "//litert/c:litert_tensor_buffer_requirements_header",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_runtime_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/vendors/amlogic/core:adla_compiler_version",
        "//litert/vendors/amlogic/core:amlogic_dispatch_info",
        "//litert/vendors/amlogic/core:amlogic_runtime_lib",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

# The dispatch .so may export only LiteRtDispatchQueryInterface, and must not
# NEEDED libLiteRt.so. manual: the .so needs @aml_npu_nn_runtime headers.
sh_test(
    name = "amlogic_dispatch_so_symbol_test",
    srcs = ["//litert/test:litert_c_api_dependency_test.sh"],
    args = [
        "LiteRtDispatchQueryInterface",
        "$(rootpath :dispatch_api_so)",
    ],
    data = [
        ":dispatch_api_so",
    ],
    tags = ["manual"],
)

# NNSDK-free logic tests: registry, call-info parsing, device/invocation
# boundary checks, tensor-buffer requirements, and the C-API smoke tests.
# Runs on x86_64 hosts; never loads libnnsdk.so.
litert_test(
    name = "dispatch_api_amlogic_test",
    tags = ["manual"],  # Needs @aml_npu_nn_runtime headers; see core/BUILD.
    srcs = [
        "amlogic_tensor_buffer.cc",
        "amlogic_tensor_buffer.h",
        "dispatch_api_amlogic_test.cc",
        "dispatch_api.cc",
        "litert_dispatch_device_context.cc",
        "litert_dispatch_device_context.h",
        "litert_dispatch_invocation_context.cc",
        "litert_dispatch_invocation_context.h",
        "registry.h",
    ],
    target_compatible_with = select({
        "//litert:android": [],
        "//litert:linux_x86_64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_header",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_model_header",
        "//litert/c:litert_options_header",
        "//litert/c:litert_tensor_buffer_header",
        "//litert/c:litert_tensor_buffer_requirements_header",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_runtime_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/vendors/amlogic/core:adla_compiler_version",
        "//litert/vendors/amlogic/core:adla_version_fbs",
        "//litert/vendors/amlogic/core:amlogic_dispatch_info",
        "//litert/vendors/amlogic/core:amlogic_runtime_lib",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
    ],
)
