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
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#

load("@build_bazel_rules_apple//apple:ios.bzl", "ios_framework", "ios_unit_test")
load("@build_bazel_rules_apple//apple:macos.bzl", "macos_dylib")

# copybara:uncomment load("//devtools/deps/check:deps_check.bzl", "check_dependencies")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_import.bzl", "cc_import")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_shared_library.bzl", "cc_shared_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_cc//cc:objc_library.bzl", "objc_library")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load(
    "//litert/build_common:litert_build_defs.bzl",
    "copy_file",
    "export_lrt_runtime_only_linkopt",
    "export_lrt_runtime_only_script",
    "export_lrt_tflite_runtime_linkopt",
    "export_lrt_tflite_runtime_script",
    "litert_c_api_library",
    "litert_size_tracking_target",
)
load(
    "//litert/build_common:special_rule.bzl",
    "exclude_wasm_target_compatible_with",
    "exclude_windows_target_compatible_with",
    "get_compatible_with_portable",
    "gles_headers",
    "gles_linkopts",
    "litert_android_linkopts",
    "litert_metal_linkopts",
    "litert_metal_opts",
)

LITERT_MIN_IOS_VERSION = "15.0"

LITERT_MIN_MACOS_VERSION = "14.0"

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
    name = "litert_common",
    srcs = ["litert_common.cc"],
    hdrs = ["litert_common.h"],
    compatible_with = get_compatible_with_portable(),
    deps = ["//litert/build_common:build_config"],
)

cc_test(
    name = "litert_common_test",
    srcs = ["litert_common_test.cc"],
    deps = [
        ":litert_common",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_custom_op_kernel",
    hdrs = ["litert_custom_op_kernel.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":litert_common",
        ":litert_layout",
    ],
)

cc_test(
    name = "litert_custom_op_test",
    srcs = ["litert_custom_op_test.cc"],
    data = ["//litert/test:testdata/simple_model_custom_op.tflite"],
    deps = [
        ":litert_common",
        ":litert_compiled_model",
        ":litert_custom_op_kernel",
        ":litert_environment",
        ":litert_environment_options",
        ":litert_layout",
        ":litert_model",
        ":litert_options",
        ":litert_tensor_buffer",
        ":litert_tensor_buffer_types",
        "//litert/cc:litert_macros",
        "//litert/test:common",
        "//litert/test:simple_model_custom_op",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_any",
    hdrs = ["litert_any.h"],
    compatible_with = get_compatible_with_portable(),
)

litert_c_api_library(
    name = "litert_metrics",
    srcs = ["litert_metrics.cc"],
    hdrs = ["litert_metrics.h"],
    # We want `compatible_with = get_compatible_with_portable()` only
    # for the header target, not for the impl target, to avoid having
    # to propagage similar `compatible_with` declarations into all the
    # transitive implementation dependencies.
    header_kwargs = {"compatible_with": get_compatible_with_portable()},
    impl_deps = ["//litert/runtime:metrics"],
    deps = [
        ":litert_any",
        ":litert_common",
    ],
)

cc_test(
    name = "litert_metrics_test",
    srcs = ["litert_metrics_test.cc"],
    deps = [
        ":litert_any",
        ":litert_common",
        ":litert_metrics",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_c_api_library(
    name = "litert_environment",
    srcs = ["litert_environment.cc"],
    hdrs = ["litert_environment.h"],
    header_deps = [":litert_environment_options_header"],
    header_kwargs = {"compatible_with": get_compatible_with_portable()},
    impl_deps = [
        ":litert_any",
        ":litert_environment_options",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_c_api",
        "//litert/cc:litert_macros",
        "//litert/core:environment",
        "//litert/runtime/accelerators:auto_registration",
    ] + select({
        "//litert/build_common:build_include_gpu_enabled": [
            "//litert/runtime:gpu_environment",
        ],
        "//conditions:default": [],
    }),
    deps = [":litert_common"],
)

litert_c_api_library(
    name = "litert_environment_options",
    srcs = ["litert_environment_options.cc"],
    hdrs = ["litert_environment_options.h"],
    # We want `compatible_with = get_compatible_with_portable()` only
    # for the header target, not for the impl target, to avoid having
    # to propagage similar `compatible_with` declarations into all the
    # transitive implementation dependencies.
    header_kwargs = {"compatible_with": get_compatible_with_portable()},
    impl_deps = [
        "//litert/cc:litert_macros",
        "//litert/core:environment_options",
    ],
    deps = [
        ":litert_any",
        ":litert_common",
        ":litert_custom_tensor_buffer",
    ],
)

cc_test(
    name = "litert_environment_options_test",
    srcs = ["litert_environment_options_test.cc"],
    deps = [
        ":litert_any",
        ":litert_common",
        ":litert_environment",
        ":litert_environment_options",
        "//litert/cc:litert_common",
        "//litert/cc:litert_expected",
        "//litert/core:environment_options",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_layout",
    srcs = ["litert_layout.cc"],
    hdrs = ["litert_layout.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [":litert_common"],
)

cc_test(
    name = "litert_layout_test",
    srcs = ["litert_layout_test.cc"],
    deps = [
        ":litert_common",
        ":litert_layout",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_model_types",
    hdrs = ["litert_model_types.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":litert_common",
        ":litert_layout",
        ":litert_op_code",
    ],
)

litert_c_api_library(
    name = "litert_model",
    srcs = ["litert_model.cc"],
    hdrs = ["litert_model.h"],
    impl_deps = [
        ":litert_layout",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "//litert/build_common:build_config",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_common",
        "//litert/core/model",
        "//litert/core/model:model_load",
        "//litert/core/util:perfetto_profiling",
        "//tflite:stderr_reporter",
        "//tflite/converter:allocation",
        "//tflite/core/c:private_c_api_types",
    ] + select({
        "//litert/build_common:build_include_npu_enabled": [
            "//litert/core/model:model_serialize",
        ],
        "//conditions:default": [],
    }),
    deps = [
        ":litert_common",
        ":litert_model_types",
        ":litert_op_code",
    ],
)

# Flavor aliases for model (NPU serialization gated by flavor)
cc_test(
    name = "litert_model_test",
    srcs = ["litert_model_test.cc"],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/test:tflite_test_data",
    ],
    deps = [
        ":litert_common",
        ":litert_environment",
        ":litert_environment_options",
        ":litert_model",
        ":litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc/internal:scoped_file",
        "//litert/core/model",
        "//litert/test:common",
        "//litert/test:matchers",
        "//tflite:stderr_reporter",
        "//tflite/converter:allocation",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_op_code",
    hdrs = ["litert_op_code.h"],
    compatible_with = get_compatible_with_portable(),
)

litert_c_api_library(
    name = "litert_op_options",
    srcs = ["litert_op_options.cc"],
    hdrs = ["litert_op_options.h"],
    impl_deps = [
        ":litert_layout",
        ":litert_op_code",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_macros",
        "//litert/core/model",
        "//tflite/converter/core:model_builder_base",
        "//tflite/c:c_api_types",
        "//tflite/schema:schema_fbs",
    ],
    deps = [":litert_common"],
)

cc_test(
    name = "litert_op_options_test",
    srcs = ["litert_op_options_test.cc"],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/test:tflite_test_data",
    ],
    tags = ["no_oss"],
    deps = [
        ":litert_common",
        ":litert_op_code",
        ":litert_op_options",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_model",
        "//litert/core/model",
        "//litert/core/model:buffer_manager",
        "//litert/test:common",
        "//litert/test:load_test_model",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_library(
    name = "litert_event_type",
    hdrs = ["litert_event_type.h"],
    compatible_with = get_compatible_with_portable(),
)

litert_c_api_library(
    name = "litert_event",
    srcs = ["litert_event.cc"],
    hdrs = ["litert_event.h"],
    impl_deps = [
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_macros",
        "//litert/runtime:event",
    ] + select({
        "//litert/build_common:build_include_gpu_enabled": [
            "@ml_drift//ml_drift/cl:opencl_wrapper",
        ],
        "//conditions:default": [],
    }),
    deps = [
        ":litert_common",
        ":litert_event_type",
        ":litert_gl_types",
        ":litert_opencl_types",
    ],
)

cc_test(
    name = "litert_event_test",
    srcs = ["litert_event_test.cc"],
    deps = [
        ":litert_common",
        ":litert_event",
        ":litert_event_type",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_tensor_buffer_types",
    hdrs = ["litert_tensor_buffer_types.h"],
    compatible_with = get_compatible_with_portable(),
)

cc_library(
    name = "litert_gl_types",
    hdrs = ["litert_gl_types.h"],
    compatible_with = get_compatible_with_portable(),
)

cc_library(
    name = "litert_opencl_types",
    hdrs = ["litert_opencl_types.h"],
    compatible_with = get_compatible_with_portable(),
    deps = ["@opencl_headers"],
)

cc_library(
    name = "litert_webgpu_types",
    hdrs = ["litert_webgpu_types.h"],
    compatible_with = get_compatible_with_portable(),
)

litert_c_api_library(
    name = "litert_tensor_buffer",
    srcs = ["litert_tensor_buffer.cc"],
    hdrs = [
        "litert_tensor_buffer.h",
        "litert_tensor_buffer_requirements.h",
    ],
    copts = litert_metal_opts(),
    header_deps = [":litert_tensor_buffer_requirements_header"],
    impl_deps = [
        ":litert_event",
        "@com_google_absl//absl/types:span",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_tensor_buffer_registry",  # buildcleaner: keep
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/core/util:perfetto_profiling",
        "//litert/runtime:tensor_buffer",
        "//litert/runtime:tensor_buffer_requirements",
        "@opencl_headers",
        ":litert_tensor_buffer_requirements_impl",
    ],
    linkopts = litert_android_linkopts() + gles_linkopts() + litert_metal_linkopts(),
    deps = [
        ":litert_common",
        ":litert_custom_tensor_buffer",
        ":litert_gl_types",
        ":litert_model_types",
        ":litert_opencl_types",
        ":litert_tensor_buffer_types",
        ":litert_webgpu_types",
    ],
)

litert_c_api_library(
    name = "litert_tensor_buffer_requirements",
    srcs = ["litert_tensor_buffer_requirements.cc"],
    hdrs = ["litert_tensor_buffer_requirements.h"],
    impl_deps = [
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/runtime:tensor_buffer_requirements",
    ],
    deps = [
        ":litert_common",
        ":litert_tensor_buffer_types",
    ],
)

cc_test(
    name = "litert_tensor_buffer_test",
    srcs = ["litert_tensor_buffer_test.cc"],
    deps = [
        ":litert_any",
        ":litert_common",
        ":litert_custom_tensor_buffer",
        ":litert_environment",
        ":litert_environment_options",
        ":litert_model_types",
        ":litert_platform_support",
        ":litert_tensor_buffer",
        ":litert_tensor_buffer_types",
        "//litert/c/internal:litert_tensor_buffer_registry",
        "//litert/cc:litert_any",
        "//litert/cc:litert_layout",
        "//litert/runtime:event",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

# copybara:uncomment_begin(google-only)
# cc_test(
#     name = "litert_tensor_buffer_cl_test",
#     srcs = ["litert_tensor_buffer_cl_test.cc"],
#     tags = [
#         "requires-gpu-sm90",  # OpenCL/MIG-compatible
#     ],
#     deps = [
#         ":litert_any",
#         ":litert_common",
#         ":litert_environment",
#         ":litert_environment_options",
#         ":litert_model_types",
#         ":litert_platform_support",
#         ":litert_tensor_buffer",
#         ":litert_tensor_buffer_types",
#         "@com_google_googletest//:gtest_main",
#         "@ml_drift//ml_drift/cl:cl_command_queue",
#         "@ml_drift//ml_drift/cl:cl_context",
#         "@ml_drift//ml_drift/cl:environment",
#         "@ml_drift//ml_drift/cl:opencl_wrapper",
#         "//litert/c/internal:litert_tensor_buffer_registry",
#         "//litert/cc:litert_any",
#         "//litert/cc:litert_layout",
#         "//litert/test:matchers",
#         "//ml_drift_delegate/delegate:buffer_handler_opencl",
#     ],
# )
#
# cc_test(
#     name = "litert_tensor_buffer_test_custom",
#     srcs = ["litert_tensor_buffer_test.cc"],
#     defines = ["LITERT_CUSTOM_TENSOR_BUFFER_TEST=1"],
#     env = {
#         "LITERT_DISABLE_OPENCL": "1",
#         "LITERT_DISABLE_OPENGL": "1",
#     },
#     tags = [
#         "requires-gpu-sm90-full",  # Vulkan/WebGPU: no driver on MIG
#     ],
#     deps = [
#         ":litert_any",
#         ":litert_common",
#         ":litert_custom_tensor_buffer",
#         ":litert_environment",
#         ":litert_environment_options",
#         ":litert_model_types",
#         ":litert_platform_support",
#         ":litert_tensor_buffer",
#         ":litert_tensor_buffer_types",
#         "@com_google_googletest//:gtest_main",
#         "@ml_drift//ml_drift/syrtis:environment",
#         "@ml_drift//ml_drift/syrtis:vulkan_wrapper",
#         "@ml_drift//ml_drift/webgpu:environment",
#         "@ml_drift//ml_drift/webgpu:webgpu_headers",
#         "//litert/c/internal:litert_tensor_buffer_registry",
#         "//litert/cc:litert_any",
#         "//litert/cc:litert_layout",
#         "//litert/runtime:event",
#         "//litert/test:matchers",
#         "//ml_drift_delegate/delegate:buffer_handler_vulkan",
#         "//ml_drift_delegate/delegate:buffer_handler_webgpu",
#         "//ml_drift_delegate/delegate:shared_vulkan_env",
#         "//third_party/vulkan_loader",
#     ],
# )
# copybara:uncomment_end

cc_test(
    name = "litert_tensor_buffer_requirements_test",
    srcs = ["litert_tensor_buffer_requirements_test.cc"],
    linkopts = litert_android_linkopts(),
    deps = [
        ":litert_common",
        ":litert_environment",
        ":litert_tensor_buffer",
        ":litert_tensor_buffer_types",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_op_resolver",
    hdrs = ["litert_op_resolver.h"],
    compatible_with = get_compatible_with_portable(),
)

litert_c_api_library(
    name = "litert_options",
    srcs = ["litert_options.cc"],
    hdrs = ["litert_options.h"],
    copts = select({
        "//litert/build_common:litert_disable_cpu": [
            "-DLITERT_DISABLE_CPU",
        ],
        "//conditions:default": [],
    }),
    # We want `compatible_with = get_compatible_with_portable()` only
    # for the header target, not for the impl target, to avoid having
    # to propagage similar `compatible_with` declarations into all the
    # transitive implementation dependencies.
    header_kwargs = {"compatible_with": get_compatible_with_portable()},
    impl_deps = [
        ":litert_opaque_options",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_macros",
        "//litert/core:options",
    ],
    deps = [
        ":litert_common",
        ":litert_custom_op_kernel",
        ":litert_op_resolver",
    ],
)

cc_test(
    name = "litert_options_test",
    srcs = ["litert_options_test.cc"],
    deps = [
        ":litert_common",
        ":litert_op_resolver",
        ":litert_opaque_options",
        ":litert_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_c_api_library(
    name = "litert_compiled_model",
    srcs = ["litert_compiled_model.cc"],
    hdrs = ["litert_compiled_model.h"],
    header_deps = [
        ":litert_environment_header",
        ":litert_metrics_header",
        ":litert_tensor_buffer_header",
    ],
    impl_deps = [
        ":litert_environment",
        ":litert_metrics",
        ":litert_model",
        ":litert_options",
        ":litert_tensor_buffer",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_common",
        "//litert/core/util:perfetto_profiling",
        "//litert/runtime:compiled_model",
    ],
    deps = [
        ":litert_common",
        ":litert_layout",
        "//litert/c/internal:litert_scheduling_info",
        "//tflite/c:c_api_types",
    ],
)

cc_test(
    name = "litert_compiled_model_test",
    srcs = ["litert_compiled_model_test.cc"],
    data = [
        "//litert/test:testdata/dynamic_add_model.tflite",
        "//litert/test:testdata/simple_model.tflite",
    ],
    deps = [
        ":litert_common",
        ":litert_compiled_model",
        ":litert_environment",
        ":litert_environment_options",
        ":litert_layout",
        ":litert_model",
        ":litert_op_resolver",
        ":litert_options",
        ":litert_tensor_buffer",
        ":litert_tensor_buffer_types",
        "//litert/c/internal:litert_logging",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_model",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# The same test as `litert_compiled_model_test` but using the shared library `libLiteRt.so`.
cc_test(
    name = "litert_compiled_model_shared_lib_test",
    srcs = ["litert_compiled_model_test.cc"],
    data = [
        "//litert/test:testdata/dynamic_add_model.tflite",
        "//litert/test:testdata/simple_model.tflite",
    ],
    tags = [
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":litert_common",
        ":litert_environment_options",
        ":litert_op_resolver",
        ":litert_runtime_c_api_shared_lib",
        ":litert_tensor_buffer_types",
        "//litert/c/internal:litert_logging",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_model",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_c_api_library(
    name = "litert_opaque_options",
    srcs = ["litert_opaque_options.cc"],
    hdrs = ["litert_opaque_options.h"],
    # We want `compatible_with = get_compatible_with_portable()` only
    # for the header target, not for the impl target, to avoid having
    # to propagage similar `compatible_with` declarations into all the
    # transitive implementation dependencies.
    header_kwargs = {"compatible_with": get_compatible_with_portable()},
    deps = [":litert_common"],
)

cc_test(
    name = "litert_opaque_options_test",
    srcs = ["litert_opaque_options_test.cc"],
    deps = [
        ":litert_common",
        ":litert_opaque_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/core:version",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_custom_tensor_buffer",
    hdrs = ["litert_custom_tensor_buffer.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":litert_common",
        ":litert_model_types",
        ":litert_tensor_buffer_types",
    ],
)

cc_library(
    name = "litert_platform_support",
    srcs = ["litert_platform_support.cc"],
    hdrs = ["litert_platform_support.h"],
    compatible_with = get_compatible_with_portable(),
    linkopts = select({
        "//litert:macos": [],
        "//litert:ios": [],
        "//litert:windows": [],
        "//conditions:default": ["-ldl"],
    }),
    deps = [
        ":litert_common",
        "//litert/c/internal:litert_platform_support_internal",
    ],
)

cc_test(
    name = "litert_platform_support_test",
    srcs = ["litert_platform_support_test.cc"],
    deps = [
        ":litert_common",
        ":litert_platform_support",
        "//litert/c/internal:litert_platform_support_internal",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_profiler_types",
    hdrs = ["litert_profiler_types.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [":litert_common"],
)

litert_c_api_library(
    name = "litert_profiler",
    srcs = ["litert_profiler.cc"],
    hdrs = ["litert_profiler.h"],
    header_kwargs = {"compatible_with": get_compatible_with_portable()},
    impl_deps = [
        "//litert/cc:litert_macros",
        "//litert/runtime:compiled_model",
        "//litert/runtime:profiler",
    ],
    deps = [
        ":litert_common",
        ":litert_profiler_event",
    ],
)

cc_library(
    name = "litert_profiler_event",
    hdrs = ["litert_profiler_event.h"],
    compatible_with = get_compatible_with_portable(),
)

cc_test(
    name = "litert_profiler_test",
    srcs = ["litert_profiler_test.cc"],
    deps = [
        ":litert_common",
        ":litert_environment",
        ":litert_profiler",
        ":litert_profiler_event",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_c_api_library(
    name = "litert_builder",
    srcs = ["litert_builder.cc"],
    hdrs = ["litert_builder.h"],
    impl_deps = [
        ":litert_model_impl",
        ":litert_op_options_impl",
        "//litert/core/model",
        "//litert/core/model:buffer_manager",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/converter/schema:schema_fbs",
    ],
    deps = [
        ":litert_common",
        ":litert_model_types",
        ":litert_op_code",
    ],
)

cc_test(
    name = "litert_builder_test",
    srcs = ["litert_builder_test.cc"],
    deps = [
        ":litert_builder",
        ":litert_common",
        ":litert_op_code",
        ":litert_op_options",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/model",
        "//litert/core/model:buffer_manager",
        "//litert/core/util:flatbuffer_tools",
        "//litert/test:matchers",
        "//tflite/converter/schema:schema_fbs",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

filegroup(
    name = "litert_model_hdrs",
    srcs = [
        "litert_model.h",
        "litert_model_types.h",
    ],
    visibility = ["//litert/core/model:__pkg__"],
)

# copybara:uncomment_begin(google-only)
# # Wrap the select() in a cc_library so LITERT_C_API_COMMON_DEPS stays a plain
# # list (OSS rules_apple macos_dylib calls list(deps) at package load time).
# cc_library(
#     name = "litert_google_tensor_privileged_options_for_c_api",
#     visibility = ["//visibility:private"],
#     deps = select({
#         "//litert:build_for_3p": [],
#         "//conditions:default": [
#             "//litert/c/options/google:litert_google_tensor_privileged_options",
#         ],
#     }),
# )
# copybara:uncomment_end

# Collection of all C API targets.
LITERT_C_API_COMMON_DEPS = [
    ":litert_any",
    ":litert_common",
    ":litert_compiled_model_impl",
    ":litert_custom_tensor_buffer",
    ":litert_options_impl",
    ":litert_event_impl",
    ":litert_environment_impl",
    ":litert_layout",
    ":litert_metrics_impl",
    ":litert_model_impl",
    ":litert_model_types",
    ":litert_op_code",
    ":litert_op_options",
    ":litert_opaque_options_impl",
    ":litert_profiler_impl",
    ":litert_builder_impl",
    ":litert_tensor_buffer_impl",
    "//litert/c/internal:litert_accelerator_registration",
    "//litert/c/internal:litert_accelerator_impl",
    "//litert/c/internal:litert_dispatch_delegate",
    "//litert/c/internal:litert_external_litert_buffer_context",
    "//litert/c/internal:litert_logging",
    "//litert/c/internal:litert_runtime_api_export",
    "//litert/c/internal:litert_tensor_buffer_registry",
    "//litert/c/options:litert_cpu_options",
    "//litert/c/options:litert_apple_coreai_options",
    "//litert/c/options:litert_arm_vulkan_ml_options",
    "//litert/c/options:litert_google_tensor_options_type",
    "//litert/c/options:litert_google_tensor_options",
    "//litert/c/options:litert_gpu_options",
    "//litert/c/options:litert_mediatek_options",
    "//litert/c/options:litert_qualcomm_options",
    "//litert/c/options:litert_intel_openvino_options",
    "//litert/c/options:litert_samsung_options",
    # copybara:uncomment_begin(google-only)
    # ":litert_google_tensor_privileged_options_for_c_api",
    # copybara:uncomment_end
]

LITERT_RUNTIME_C_API_DARWIN_FORCE_LINKOPTS = [
    # The macOS/iOS dylib must export the full LiteRt C API surface. The
    # exported-symbols list allows these symbols, but it does not force archive
    # members into the link. Pull one symbol from litert_builder.cc so the
    # complete builder C API object is kept for dynamic-runtime C++ wrappers.
    "-u",
    "_LiteRtBuilderBuildOp",
]

# This test verifies that the C API header files can build via C compiler.
cc_test(
    name = "litert_c_api_common_test",
    srcs = ["litert_c_api_common_test.c"],
    copts = ["--std=c11"],
    linkopts = ["-ldl"],
    deps = LITERT_C_API_COMMON_DEPS + [
        ":litert_platform_support",
        ":litert_profiler_event",
        "//litert/c/internal:litert_runtime_builtin_header",
        "//litert/c/internal:litert_runtime_context_testonly",
        "//litert/c/options:litert_compiler_options",
        "//litert/c/options:litert_runtime_options",
        "//litert/c/options:litert_webnn_options",
    ],
)

# TODO: b/437381008
cc_library(
    name = "litert_runtime_c_api_so_shim",
    linkopts = select({
        "//litert:macos": [],
        "//litert:ios": [],
        "//conditions:default": [
            "-Wl,--undefined-glob=LiteRt*",
            "-Wl,--undefined=kLiteRtRuntimeBuiltin",
            "-Wl,--undefined-glob=TfLiteFloatArray*",
            "-Wl,--undefined-glob=TfLiteIntArray*",
            "-Wl,--undefined-glob=TfLiteOpaque*",
            "-Wl,--undefined-glob=TfLiteOperator*",
            "-Wl,--undefined=TfLiteQuantizationTypeGetName",
            "-Wl,--undefined=TfLiteTypeGetName",
        ],
    }),
    deps = LITERT_C_API_COMMON_DEPS,
)

# Build `litert/c:litert_runtime_c_api_so` for `libLiteRt.so`.
cc_shared_library(
    name = "litert_runtime_c_api_so",
    additional_linker_inputs = export_lrt_runtime_only_script(),
    shared_lib_name = "libLiteRt.so",
    target_compatible_with = exclude_windows_target_compatible_with() +
                             exclude_wasm_target_compatible_with(),
    user_link_flags = export_lrt_runtime_only_linkopt() + select({
        "//litert:macos": ["-Wl,-install_name,@rpath/libLiteRt.so"],
        "//litert:ios": ["-Wl,-install_name,@rpath/libLiteRt.so"],
        "//conditions:default": ["-Wl,-soname=libLiteRt.so"],
    }) + litert_android_linkopts(),
    deps = [":litert_runtime_c_api_so_shim"],
)

# Size-tracking variant of libLiteRt.so for WeightWatcher (litert.blueprint).
# Not for distribution; see litert_size_tracking_target.
litert_size_tracking_target(
    name = "litert_runtime_c_api_so_ww",
    target = ":litert_runtime_c_api_so",
)

sh_test(
    name = "litert_runtime_c_api_so_symbol_test",
    srcs = ["litert_runtime_c_api_so_symbol_test.sh"],
    data = [
        "litert_runtime_c_api_so_symbols.txt",
        ":libLiteRt.so",
    ],
    tags = [
        "noios",
        "nomacos",
        "nowindows",
    ],
)

# Unstripped binary linking all LiteRt* C API and Lrt* option entrypoints,
# used for symbol leak testing.
cc_binary(
    name = "litert_runtime_for_symbol_test",
    testonly = True,
    srcs = ["litert_c_api_common_test.c"],
    copts = ["--std=c11"],
    features = ["-legacy_whole_archive"],
    linkopts = select({
        "//litert:macos": [],
        "//litert:ios": [],
        "//litert:windows": [],
        "//conditions:default": [
            "-Wl,--gc-sections",
            "-Wl,--as-needed",
            "-Wl,--undefined-glob=LiteRt*",
            "-Wl,--undefined-glob=Lrt*",
            "-Wl,--undefined=kLiteRtRuntimeBuiltin",
            "-Wl,--export-dynamic-symbol=LiteRt*",
            "-Wl,--export-dynamic-symbol=Lrt*",
            "-Wl,--export-dynamic-symbol=kLiteRtRuntimeBuiltin",
        ],
    }) + litert_android_linkopts(),
    linkstatic = 1,
    # copybara:uncomment malloc = "//base:system_malloc",
    deps = LITERT_C_API_COMMON_DEPS + [
        ":litert_platform_support",
        ":litert_profiler_event",
        "//litert/c/internal:litert_runtime_builtin_header",
        "//litert/c/internal:litert_runtime_context_testonly",
        "//litert/c/options:litert_compiler_options",
        "//litert/c/options:litert_runtime_options",
        "//litert/c/options:litert_webnn_options",
    ],
)

sh_test(
    name = "litert_runtime_symbol_test",
    srcs = ["//litert/test:litert_runtime_symbol_test.sh"],
    args = [
        "$(rootpath :litert_runtime_for_symbol_test)",
    ],
    data = [
        ":litert_runtime_for_symbol_test",
    ],
    tags = [
        "noios",
        "nomacos",
        "nowindows",
    ],
)

macos_dylib(
    name = "build_litert_runtime_c_api_dylib",
    exported_symbols_lists = export_lrt_runtime_only_script(),
    linkopts = [
        "-install_name @rpath/libLiteRt.dylib",
        "-headerpad_max_install_names",
    ] + LITERT_RUNTIME_C_API_DARWIN_FORCE_LINKOPTS,
    minimum_os_version = LITERT_MIN_MACOS_VERSION,
    deps = LITERT_C_API_COMMON_DEPS,
)

copy_file(
    name = "litert_runtime_c_api_dylib",
    src = ":build_litert_runtime_c_api_dylib",
    target = "libLiteRt.dylib",
)

ios_framework(
    name = "build_litert_runtime_c_api_framework",
    bundle_id = "com.google.litert.runtime",
    bundle_name = "libLiteRt.dylib",
    exported_symbols_lists = export_lrt_runtime_only_script(),
    families = [
        "iphone",
        "ipad",
    ],
    # copybara:uncomment google_create_srl_bindings_module = False,
    infoplists = ["LiteRtInfo.plist"],
    linkopts = [
        "-install_name @rpath/libLiteRt.dylib",
        "-headerpad_max_install_names",
    ] + LITERT_RUNTIME_C_API_DARWIN_FORCE_LINKOPTS,
    minimum_os_version = LITERT_MIN_IOS_VERSION,
    tags = ["notap"],
    deps = LITERT_C_API_COMMON_DEPS,
)

# Target for windows libLiteRt.dll.
cc_binary(
    name = "libLiteRt",
    features = ["-static_link_msvcrt"],
    linkshared = 1,
    tags = [
        "nobuilder",
        "notap",
        "windows",
    ],
    target_compatible_with = ["@platforms//os:windows"],
    visibility = ["//visibility:private"],
    win_def_file = ":windows_exported_symbols.def",
    deps = LITERT_C_API_COMMON_DEPS,
)

alias(
    name = "litert_runtime_c_api_dll",
    actual = ":libLiteRt",
)

filegroup(
    name = "litert_runtime_c_api_dll_interface_lib",
    srcs = [":litert_runtime_c_api_dll"],
    output_group = "interface_library",
)

# Import library to link libLiteRt.dll.
cc_import(
    name = "litert_runtime_c_api_dll_import",
    interface_library = ":litert_runtime_c_api_dll_interface_lib",
    shared_library = ":litert_runtime_c_api_dll",
    target_compatible_with = ["@platforms//os:windows"],
)

alias(
    name = "litert_runtime_c_api_import",
    actual = ":litert_runtime_c_api_dll_import",
)

exports_files(srcs = ["windows_exported_symbols.def"])

# TODO: b/437381008
cc_library(
    name = "litert_tflite_runtime_c_api_so_shim",
    linkopts = select({
        "//litert:macos": [],
        "//litert:ios": [],
        "//conditions:default": ["-Wl,--undefined-glob=LiteRt*"],
    }),
    deps = LITERT_C_API_COMMON_DEPS + [
        "//tflite/c:c_api",
        "//tflite/c:c_api_experimental",
    ],
)

# Build `litert/c:litert_tflite_runtime_c_api_so` for `libLiteRt.so`.
# Warning:Don't build it together with `litert_runtime_c_api_so` in one command.
# When bazel analyzed the build graph, it detected that two different actions would
# produce the same output file path. This violates bazel's fundamental principle that
# each output file must have exactly one producer action. Hence the error:
cc_shared_library(
    name = "litert_tflite_runtime_c_api_so",
    additional_linker_inputs = export_lrt_tflite_runtime_script(),
    shared_lib_name = "libLiteRt.so",
    tags = ["manual"],  # To prevent build together with `litert_runtime_c_api_so`.
    target_compatible_with = exclude_windows_target_compatible_with() +
                             exclude_wasm_target_compatible_with(),
    user_link_flags = export_lrt_tflite_runtime_linkopt() + litert_android_linkopts(),
    deps = [":litert_tflite_runtime_c_api_so_shim"],
)

SELECT_LITERT_RUNTIME_C_API_SHARED_LIB = select({
    "//litert:ios": [":litert_runtime_c_api_dylib"],
    "//litert:macos": [":litert_runtime_c_api_dylib"],
    "//litert:windows": [],
    # The Emscripten toolchain can't emit a shared library; wasm clients link
    # the LiteRT runtime statically.
    "//litert:emscripten": [],
    "//conditions:default": [":litert_runtime_c_api_so"],
})

# Allows referring to the above as a target with the name :libLiteRt.so.
filegroup(
    name = "libLiteRt.so",
    srcs = SELECT_LITERT_RUNTIME_C_API_SHARED_LIB,
    visibility = ["//litert:litert_public"],
)

filegroup(
    name = "c_api_headers",
    srcs = glob(
        ["litert_*.h"],
        exclude = ["litert_common.h"],
    ),
    visibility = ["//visibility:private"],
)

# This is cc_library target based on `libLiteRt.so`.
cc_library(
    name = "litert_runtime_c_api_shared_lib",
    srcs = SELECT_LITERT_RUNTIME_C_API_SHARED_LIB,
    hdrs = [
        ":c_api_headers",
        "//litert/c/internal:internal_headers",
        "//litert/c/options:options_headers",
        "//tflite:builtin_ops.h",  # Needed for litert/c/litert_op_code.h
        "//tflite/c:tensorflowlite_c_api_hdrs_filegroup",  # Needed for litert/c/litert_model.h
        "//tflite/core/c:headers_filegroup",
    ],
    linkopts = select({
        "//litert:ios": ["-Wl,-rpath,@loader_path"],
        "//litert:macos": ["-Wl,-rpath,@loader_path"],
        "//conditions:default": [],
    }),
    linkstatic = 1,
    # Make the target public to allow clients to bundle libLiteRt.so
    visibility = ["//litert:litert_public"],
    deps = [
        ":litert_common",
        ":litert_opencl_types",
        ":litert_webgpu_types",
        # only depend on headers
        "@com_google_absl//absl/types:span",
        "//litert/c/internal:litert_runtime_c_api",
        "//litert/c/internal:litert_scheduling_info",
        "@opencl_headers",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//tflite/core/api",
        "//tflite/profiling:memory_info",
        "//tflite/profiling:profile_buffer",
        "//litert/build_common:build_config",
    ] + gles_headers() + select({
        "//litert:windows": [":litert_runtime_c_api_dll_import"],
        "//conditions:default": [],
    }),
)

# copybara:uncomment_begin(google-only)
# # Check that litert runtime doesn't depend on MLIR.
# check_dependencies(
#     name = "litert_runtime_c_api_no_mlir_deps_test",
#     of = [":litert_runtime_c_api_shared_lib"],
#     dont_match_regexp = "^//third_party/llvm/llvm-project/mlir",
#     tags = ["nowindows"],
# )
#
# # Prevent LiteRT C API and runtime implementations from directly depending on
# # absl::StrFormat, which pulls FormatPack and formatting tables into minimal builds.
# check_dependencies(
#     name = "litert_c_api_no_str_format_deps_test",
#     of = [
#         ":litert_compiled_model_impl",
#         ":litert_environment_impl",
#         ":litert_event_impl",
#         ":litert_model_impl",
#         ":litert_options_impl",
#         ":litert_tensor_buffer_impl",
#         "//litert/compiler/plugin:compiler_plugin",
#         "//litert/core/model",
#         "//litert/core/model:model_buffer",
#         "//litert/runtime:compiled_model",
#         "//litert/runtime:gpu_environment",
#         "//litert/runtime:profiler_summarizer",
#         "//litert/runtime/dispatch:dispatch_delegate",
#         "//litert/runtime/dispatch:dispatch_delegate_kernel",
#         "//weight_loader:external_weight_loader",
#     ],
#     depth = 1,
#     dont_match_regexp = "^//third_party/absl/strings:str_format$",
#     tags = ["nowindows"],
# )
#
# # Prevent LiteRT C API and core runtime implementations from directly depending on
# # absl::Status and absl::StatusOr, which pull CordRep and StatusRep into minimal builds.
# check_dependencies(
#     name = "litert_c_api_no_status_deps_test",
#     of = [
#         ":litert_compiled_model_impl",
#         ":litert_environment_impl",
#         ":litert_event_impl",
#         ":litert_model_impl",
#         ":litert_options_impl",
#         ":litert_tensor_buffer_impl",
#         "//litert/runtime:compiled_model",
#     ],
#     depth = 1,
#     dont_match_regexp = "^//third_party/absl/status(:.*)?$",
#     tags = ["nowindows"],
# )
# copybara:uncomment_end

exports_files(srcs = glob(["litert_*.h"]))

objc_library(
    name = "litert_tensor_buffer_test_library",
    testonly = True,
    srcs = ["litert_tensor_buffer_test.mm"],
    tags = ["objc"],
    deps = [
        ":litert_any",
        ":litert_common",
        ":litert_environment",
        ":litert_environment_options",
        ":litert_model",
        ":litert_tensor_buffer",
        ":litert_tensor_buffer_types",
        # Dependency placeholder: apple_frameworks Metal,
        # Dependency placeholder: apple_frameworks XCTest,
        "//litert/cc:litert_any",
        "//litert/cc:litert_layout",
        "//litert/runtime/accelerators/gpu:ml_drift_metal_accelerator",
    ],
)

ios_unit_test(
    name = "litert_tensor_buffer_test_ios",
    minimum_os_version = LITERT_MIN_IOS_VERSION,
    # copybara:uncomment requires_booted_simulator = True,
    runner = "@build_bazel_rules_apple//apple/testing/default_runner:ios_default_runner",
    deps = [":litert_tensor_buffer_test_library"],
)

# Files that make up the LiteRT C++ SDK.
#
# lint IfChange(litert_cc_sdk_files)
filegroup(
    name = "litert_cc_sdk_files",
    srcs = [
        "litert_any.h",
        "litert_builder.h",
        "litert_common.cc",
        "litert_common.h",
        "litert_compiled_model.h",
        "litert_custom_op_kernel.h",
        "litert_custom_tensor_buffer.h",
        "litert_environment.h",
        "litert_environment_options.h",
        "litert_event.h",
        "litert_event_type.h",
        "litert_gl_types.h",
        "litert_layout.cc",
        "litert_layout.h",
        "litert_metrics.h",
        "litert_model.h",
        "litert_model_types.h",
        "litert_op_code.h",
        "litert_op_options.h",
        "litert_op_resolver.h",
        "litert_opaque_options.h",
        "litert_opencl_types.h",
        "litert_options.h",
        "litert_platform_support.cc",
        "litert_platform_support.h",
        "litert_profiler.h",
        "litert_profiler_event.h",
        "litert_tensor_buffer.h",
        "litert_tensor_buffer_requirements.h",
        "litert_tensor_buffer_types.h",
        "litert_webgpu_types.h",
    ],
    visibility = ["//litert/cc_sdk:__pkg__"],
)
# lint ThenChange(litert/cc_sdk/litert_cc_sdk_hdrs.txt, litert/cc_sdk/litert_cc_sdk_srcs.txt)
