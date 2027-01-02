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

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//litert/build_common:litert_build_defs.bzl", "litert_dispatch_api")
load("//litert/build_common:special_rule.bzl", "gles_linkopts", "litert_metal_opts")
load("//litert/integration_test:litert_device.bzl", "litert_device_test")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:litert_internal_users"],
)

config_setting(
    name = "windows_msvc",
    constraint_values = ["@platforms//os:windows"],
    # copybara:uncomment_begin(google-only)
    # flag_values = {"//tools/cpp:compiler": "msvc"},
    # copybara:uncomment_end
)

# copybara:uncomment_begin(google-only)
# config_setting(
#     name = "windows_lexan",
#     constraint_values = ["@platforms//os:windows"],
#     flag_values = {"//tools/cpp:compiler": "lexan"},
# )
# copybara:uncomment_end

# copybara:comment_begin(oss-only)
config_setting(
    name = "windows_lexan",
    values = {
        "compiler": "lexan",
        "cpu": "x64_windows",
    },
)
# copybara:comment_end

# Dispatch API implementation, it is used by the dispatch delegate to call the vendor's dispatch
# API.
cc_library(
    name = "dispatch",
    srcs = ["litert_dispatch.cc"],
    hdrs = [
        "//litert/vendors/c:litert_dispatch.h",
        "//litert/vendors/c:litert_dispatch_api.h",
    ],
    copts = select({
        ":windows_msvc": [
            "/DLITERT_COMPILE_LIBRARY",
            "/wd4018",  # -Wno-sign-compare
        ],
        ":windows_lexan": [
            "-DLITERT_COMPILE_LIBRARY",
            "-Wno-sign-compare",
        ],
        "//conditions:default": [],
    }),
    deps = [
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_header",
        "//litert/c:litert_environment_options",
        "//litert/c:litert_metrics",
        "//litert/c:litert_model_types",
        "//litert/c:litert_profiler_types",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/c/internal:litert_tensor_buffer_registry_header",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_shared_library",
        "//litert/core:dynamic_loading",
        "//litert/core:version",
        "//litert/core/util:perfetto_profiling",
        "@com_google_absl//absl/strings:string_view",
    ],
    alwayslink = 1,
)

cc_library(
    name = "dispatch_test_helper",
    testonly = True,
    hdrs = ["litert_dispatch_test_helper.h"],
    deps = [":dispatch"],
)

cc_library(
    name = "dispatch_kernel_interface",
    hdrs = [
        "dispatch_kernel_interface.h",
        "shared_kernel_resources.h",
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/runtime:external_litert_buffer_context",
        "//litert/runtime:metrics",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//tflite/c:c_api_types",
        "//tflite/c:common",
        "//tflite/delegates/utils:simple_opaque_delegate",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:node_hash_map",
    ],
)

cc_library(
    name = "dispatch_opaque_options",
    srcs = ["dispatch_opaque_options.cc"],
    hdrs = ["dispatch_opaque_options.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_opaque_options",
        "//litert/cc/internal:litert_handle",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "dispatch_opaque_options_test",
    srcs = ["dispatch_opaque_options_test.cc"],
    deps = [
        ":dispatch_opaque_options",
        "//litert/c:litert_common",
        "//litert/cc:litert_opaque_options",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "dispatch_delegate_kernel_test",
    srcs = ["dispatch_delegate_kernel_test.cc"],
    deps = [
        ":dispatch_delegate",
        ":dispatch_delegate_kernel",
        "//litert/c:litert_environment",
        "//litert/core:dispatch_op_schema",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "dispatch_delegate_test",
    srcs = ["dispatch_delegate_test.cc"],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/vendors/examples:example_dispatch_so",
        "//litert/vendors/examples:example_plugin_so_data",
    ],
    deps = [
        ":dispatch",
        ":dispatch_delegate_kernel",
        "//litert/c:litert_common",
        "//litert/c:litert_profiler_types",
        "//litert/c/internal:litert_dispatch_delegate",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_common",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/internal:litert_compiled_model_next",
        "//litert/test:common",
        "//litert/test:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "dispatch_delegate_async_test",
    srcs = ["dispatch_delegate_async_test.cc"],
    data = [
        ":libLiteRtDispatch_Mock_Async.so",
        "//litert/test:mlir_test_data",
        "//litert/vendors/examples:example_dispatch_so",
        "//litert/vendors/examples:example_plugin_so_data",
    ],
    tags = [
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":dispatch",
        ":dispatch_delegate_kernel",
        "//litert/c:litert_common",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_event",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/test:common",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_dispatch_api(
    name = "mock_async_dispatch",
    srcs = ["mock_async_dispatch.cc"],
    copts = select({
        ":windows_msvc": [
            "/DLITERT_COMPILE_LIBRARY",
            "/wd4018",  # -Wno-sign-compare
        ],
        ":windows_lexan": [
            "-DLITERT_COMPILE_LIBRARY",
            "-Wno-sign-compare",
        ],
        "//conditions:default": [],
    }),
    export_litert_only = True,
    shared_lib_name = "mock_async_dispatch_so",
    so_name = "libLiteRtDispatch_Mock_Async.so",
    tags = [
        "nomacos",
        "nowindows",
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_absl//absl/container:flat_hash_map",
    ],
)

cc_test(
    name = "dispatch_delegate_scheduling_info_test",
    srcs = ["dispatch_delegate_scheduling_info_test.cc"],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/vendors/examples:example_dispatch_so",
        "//litert/vendors/examples:example_plugin_so_data",
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/cc:litert_common",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/internal:litert_compiled_model_next",
        "//litert/test:common",
        "//litert/test:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# copybara:uncomment_begin(g3)
# cc_test(
#     name = "dispatch_delegate_device_context_test",
#     srcs = ["dispatch_delegate_device_context_test.cc"],
#     data = [
#         "//tflite:testdata/multi_signatures.bin",
#     ],
#     deps = [
#         ":dispatch_opaque_options",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/base:no_destructor",
#         "//litert/c:litert_common",
#         "//litert/c:litert_model_types",
#         "//litert/c:litert_options",
#         "//litert/cc:litert_environment",
#         "//litert/cc:litert_options",
#         "//litert/cc/internal:litert_dispatch_delegate",
#         "//litert/core/util:flatbuffer_tools",
#         "//litert/runtime:external_litert_buffer_context",
#         "//litert/runtime:tensor_identifier",
#         "//litert/test:common",
#         "//litert/test:matchers",
#         "//litert/vendors/c:litert_dispatch_c_api",
#         "//tflite:framework_stable",
#         "//tflite/c:c_api_types",
#         "//tflite/c:common",
#     ],
# )
# copybara:uncomment_end(g3)

cc_test(
    name = "dispatch_delegate_custom_buffer_test",
    srcs = ["dispatch_delegate_custom_buffer_test.cc"],
    deps = [
        ":dispatch",
        ":dispatch_test_helper",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_options",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/core:environment",
        "//litert/runtime:tensor_buffer_registry_header",
        "//litert/test:matchers",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "dispatch_delegate_kernel",
    srcs = [
        "dispatch_delegate_kernel.cc",
    ],
    hdrs = [
        "dispatch_delegate_kernel.h",
    ],
    copts = litert_metal_opts(),
    deps = [
        ":dispatch",
        ":dispatch_kernel_interface",
        ":dispatch_opaque_options",
        "//litert/c:litert_common",
        "//litert/c:litert_event_type",
        "//litert/c:litert_metrics",
        "//litert/c:litert_tensor_buffer",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c/internal:litert_dispatch_headers",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_opaque_options",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_tflite_error_status_builder",
        "//litert/core:dispatch_op_schema",
        "//litert/runtime:event",
        "//litert/runtime:external_litert_buffer_context",
        "//litert/runtime:metrics",
        "//litert/runtime:tensor_buffer",
        "//litert/runtime:tensor_buffer_requirements",
        "//litert/runtime:tfl_utils",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//tflite/c:c_api",
        "//tflite/c:c_api_opaque",
        "//tflite/c:c_api_types",
        "//tflite/c:common",
        "//tflite/core/c:private_c_api_opaque_without_op_resolver",
        "//tflite/delegates/utils:simple_opaque_delegate",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:node_hash_map",
        "@com_google_absl//absl/container:node_hash_set",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "dispatch_kernel_facade",
    srcs = [
        "dispatch_kernel_facade.cc",
    ],
    hdrs = [
        "dispatch_kernel_facade.h",
    ],
    copts = litert_metal_opts(),
    local_defines = select({
        "//litert:build_for_3p": ["BUILD_FOR_3P"],
        "//conditions:default": [],
    }),
    deps = [
        ":dispatch_delegate_kernel",
        ":dispatch_kernel_interface",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//tflite/c:c_api_types",
        "//tflite/c:common",
        "@com_google_absl//absl/types:span",
    ] + select({
        "//litert:build_for_3p": [],
        "//conditions:default": [
            # copybara:uncomment_begin(google-only)
            # "//litert/runtime/dispatch/fabric:fabric_kernel",
            # copybara:uncomment_end
        ],
    }),
)

cc_library(
    name = "dispatch_delegate",
    srcs = [
        "dispatch_delegate.cc",
    ],
    hdrs = [
        "//litert/c/internal:litert_dispatch_delegate.h",
        "//litert/cc/internal:litert_dispatch_delegate.h",
    ],
    copts = litert_metal_opts(),
    deps = [
        ":dispatch",
        ":dispatch_kernel_facade",
        ":dispatch_kernel_resources",
        ":dispatch_opaque_options",
        "//litert/c:litert_common",
        "//litert/c:litert_metrics",
        "//litert/c:litert_profiler_types",
        "//litert/c:litert_tensor_buffer",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c/internal:litert_dispatch_headers",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_opaque_options",
        "//litert/cc/internal:litert_handle",
        "//litert/core:build_stamp",
        "//litert/core:options",
        "//litert/runtime:external_litert_buffer_context",
        "//litert/runtime:metrics",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//tflite/c:c_api",
        "//tflite/c:c_api_opaque",
        "//tflite/c:c_api_types",
        "//tflite/c:common",
        "//tflite/delegates/utils:simple_opaque_delegate",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "litert_dispatch_dummy",
    srcs = ["litert_dispatch_dummy.cc"],
    copts = select({
        ":windows_msvc": [
            "/DLITERT_COMPILE_LIBRARY",
            "/wd4018",  # -Wno-sign-compare
        ],
        ":windows_lexan": [
            "-DLITERT_COMPILE_LIBRARY",
            "-Wno-sign-compare",
        ],
        "//conditions:default": [],
    }),
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_metrics",
        "//litert/c:litert_model_types",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/vendors/c:litert_dispatch_c_api",
    ],
    alwayslink = 1,
)

litert_device_test(
    name = "dispatch_delegate_google_tensor_test",
    srcs = ["dispatch_delegate_google_tensor_test.cc"],
    backend_id = "google_tensor",
    data = [
        "//litert/test:testdata/shared_input_cpu_npu_google_tensor_precompiled.tflite",
        "//litert/test:testdata/simple_model_npu_google_tensor_precompiled.tflite",
    ],
    features = select({
        "//tools/cc_target_os:android": ["-layering_check"],
        "//conditions:default": [],
    }),
    linkopts = gles_linkopts(),
    # TODO: gt team update visibility.
    tags = [
        "nobuilder",
        "notap",
    ],
    deps = [
        ":dispatch_delegate",
        ":dispatch_opaque_options",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        # copybara:uncomment "//third_party/darwinn/driver_shared/fence:fence_test_util",
        "//litert/c:litert_common",
        "//litert/c:litert_runtime_c_api_shared_lib",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_event",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_model",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc:litert_tensor_buffer_requirements",
        "//litert/cc:litert_tensor_buffer_types",
        "//litert/cc/internal:litert_compiled_model_next",
        "//litert/cc/internal:litert_handle",
        "//litert/core/util:flatbuffer_tools",
        "//litert/runtime:external_litert_buffer_context",
        "//litert/runtime:tensor_buffer",
        "//litert/runtime:tensor_buffer_requirements",
        "//litert/runtime:tensor_identifier",
        "//litert/runtime:tfl_utils",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_model_npu",
        "//tflite:framework",
        "//tflite/c:c_api_opaque",
    ],
)

litert_device_test(
    name = "dispatch_delegate_cascade_google_tensor_test",
    srcs = ["dispatch_delegate_cascade_google_tensor_test.cc"],
    backend_id = "google_tensor",
    data = [
        "//litert/test:testdata/simple_cascade_model_npu.tflite",
        "//litert/test:testdata/simple_model_google_tensor.bin",
    ],
    features = select({
        "//tools/cc_target_os:android": ["-layering_check"],
        "//conditions:default": [],
    }),
    linkopts = gles_linkopts(),
    deps = [
        ":dispatch_delegate",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        # copybara:uncomment "//third_party/darwinn/driver_shared/fence:fence_test_util",
        "//litert/c:litert_common",
        "//litert/c:litert_runtime_c_api_shared_lib",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_model",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc:litert_tensor_buffer_types",
        "//litert/core/model:model_buffer",
        "//litert/core/util:flatbuffer_tools",
        "//litert/runtime:external_litert_buffer_context",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_cascade_model_npu",
        "//tflite:framework",
        "//tflite/c:c_api_opaque",
    ],
)

litert_device_test(
    name = "dispatch_delegate_mixed_cascade_google_tensor_test",
    srcs = ["dispatch_delegate_mixed_cascade_google_tensor_test.cc"],
    backend_id = "google_tensor",
    data = [
        "//litert/test:testdata/simple_mixed_cascade_model_npu.tflite",
        "//litert/test:testdata/simple_model_google_tensor.bin",
    ],
    features = select({
        "//tools/cc_target_os:android": ["-layering_check"],
        "//conditions:default": [],
    }),
    linkopts = gles_linkopts(),
    deps = [
        ":dispatch_delegate",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        # copybara:uncomment "//third_party/darwinn/driver_shared/fence:fence_test_util",
        "//litert/c:litert_common",
        "//litert/c:litert_runtime_c_api_shared_lib",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_model",
        "//litert/cc:litert_tensor_buffer",
        "//litert/core/model:model_buffer",
        "//litert/core/util:flatbuffer_tools",
        "//litert/runtime:external_litert_buffer_context",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_mixed_cascade_model_npu",
        "//tflite:framework",
        "//tflite/c:c_api_opaque",
    ],
)

litert_device_test(
    name = "dispatch_delegate_qualcomm_test",
    srcs = ["dispatch_delegate_qualcomm_test.cc"],
    backend_id = "qualcomm",
    data = [
        "//litert/test:testdata/shared_input_cpu_npu.tflite",
        "//litert/test:testdata/simple_model_npu.tflite",
        "//litert/test:testdata/simple_model_qualcomm.bin",
    ],
    deps = [
        ":dispatch_opaque_options",
        "//litert/c:litert_common",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_model",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc:litert_tensor_buffer_requirements",
        "//litert/cc:litert_tensor_buffer_types",
        "//litert/cc/internal:litert_dispatch_delegate",
        "//litert/runtime:external_litert_buffer_context",
        "//litert/runtime:tensor_buffer",
        "//litert/runtime:tensor_buffer_requirements",
        "//litert/runtime:tensor_identifier",
        "//litert/runtime:tfl_utils",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_model_npu",
        "//tflite:framework",
        "//tflite/c:c_api_opaque",
        "//tflite/c:common",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_device_test(
    name = "dispatch_delegate_cascade_qualcomm_test",
    srcs = ["dispatch_delegate_cascade_qualcomm_test.cc"],
    backend_id = "qualcomm",
    data = [
        "//litert/test:testdata/simple_cascade_model_npu.tflite",
        "//litert/test:testdata/simple_model_qualcomm.bin",
    ],
    deps = [
        ":dispatch_delegate",
        "//litert/c:litert_common",
        "//litert/c:litert_runtime_c_api_shared_lib",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_model",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/internal:litert_dispatch_delegate",
        "//litert/core/model:model_buffer",
        "//litert/core/util:flatbuffer_tools_testonly",
        "//litert/runtime:external_litert_buffer_context",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_cascade_model_npu",
        "//tflite:framework",
        "//tflite/c:c_api_opaque",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_device_test(
    name = "dispatch_delegate_mixed_cascade_qualcomm_test",
    srcs = ["dispatch_delegate_mixed_cascade_qualcomm_test.cc"],
    backend_id = "qualcomm",
    data = [
        "//litert/test:testdata/simple_mixed_cascade_model_npu.tflite",
        "//litert/test:testdata/simple_model_qualcomm.bin",
    ],
    deps = [
        ":dispatch_delegate",
        "//litert/c:litert_common",
        "//litert/c:litert_runtime_c_api_shared_lib",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_model",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/internal:litert_dispatch_delegate",
        "//litert/core/model:model_buffer",
        "//litert/core/util:flatbuffer_tools_testonly",
        "//litert/runtime:external_litert_buffer_context",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_mixed_cascade_model_npu",
        "//tflite:framework",
        "//tflite/c:c_api_opaque",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_device_test(
    name = "dispatch_delegate_mediatek_test",
    srcs = ["dispatch_delegate_mediatek_test.cc"],
    backend_id = "mediatek",
    data = [
        "//litert/test:testdata/shared_input_cpu_npu.tflite",
        "//litert/test:testdata/simple_model_mtk.bin",
        "//litert/test:testdata/simple_model_npu.tflite",
    ],
    deps = [
        ":dispatch_delegate",
        ":dispatch_opaque_options",
        "//litert/c:litert_common",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_model",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc:litert_tensor_buffer_requirements",
        "//litert/cc:litert_tensor_buffer_types",
        "//litert/runtime:external_litert_buffer_context",
        "//litert/runtime:tensor_buffer",
        "//litert/runtime:tensor_buffer_requirements",
        "//litert/runtime:tensor_identifier",
        "//litert/runtime:tfl_utils",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_model_npu",
        "//tflite:framework",
        "//tflite/c:c_api_opaque",
        "//tflite/c:common",
        "//tflite/kernels:builtin_ops",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_device_test(
    name = "dispatch_delegate_cascade_mediatek_test",
    srcs = ["dispatch_delegate_cascade_mediatek_test.cc"],
    backend_id = "mediatek",
    data = [
        "//litert/test:testdata/simple_cascade_model_npu.tflite",
        "//litert/test:testdata/simple_model_mtk.bin",
    ],
    deps = [
        ":dispatch_delegate",
        "//litert/c:litert_common",
        "//litert/c:litert_runtime_c_api_shared_lib",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_model",
        "//litert/cc:litert_tensor_buffer",
        "//litert/core/model:model_buffer",
        "//litert/core/util:flatbuffer_tools",
        "//litert/runtime:external_litert_buffer_context",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_cascade_model_npu",
        "//tflite:framework",
        "//tflite/c:c_api_opaque",
        "//tflite/c:common",
        "//tflite/kernels:builtin_ops",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_device_test(
    name = "dispatch_delegate_mixed_cascade_mediatek_test",
    srcs = ["dispatch_delegate_mixed_cascade_mediatek_test.cc"],
    backend_id = "mediatek",
    data = [
        "//litert/test:testdata/simple_mixed_cascade_model_npu.tflite",
        "//litert/test:testdata/simple_model_mtk.bin",
    ],
    deps = [
        ":dispatch_delegate",
        "//litert/c:litert_common",
        "//litert/c:litert_runtime_c_api_shared_lib",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_model",
        "//litert/cc:litert_tensor_buffer",
        "//litert/core/model:model_buffer",
        "//litert/core/util:flatbuffer_tools",
        "//litert/runtime:external_litert_buffer_context",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_mixed_cascade_model_npu",
        "//tflite:framework",
        "//tflite/c:c_api_opaque",
        "//tflite/c:common",
        "//tflite/kernels:builtin_ops",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "dispatch_kernel_resources",
    hdrs = ["shared_kernel_resources.h"],
)
