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

# copybara:uncomment_begin(google-only)
# load("//litert/integration_test/google:devices.bzl", "LITERT_GPU_ANDROID_DEVICES")
#
# copybara:uncomment_end
load("@build_bazel_rules_apple//apple:ios.bzl", "ios_unit_test")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_cc//cc:objc_library.bzl", "objc_library")
load("//litert/build_common:litert_build_defs.bzl", "cc_library_with_testonly_vis")
load("//litert/build_common:special_rule.bzl", "get_compatible_with_portable", "gles_linkopts", "gms_litert_cc_test", "litert_android_linkopts", "litert_compiled_model_test_gms_deps")
load("//litert/integration_test:litert_device.bzl", "litert_device_exec", "litert_device_test")

LITERT_MIN_IOS_VERSION = "15.0"

# TODO(b/502961597): Re-enable litert_tensor_buffer_test_cc_macos test once the test is fixed.
# LITERT_MIN_MACOS_VERSION = "14.0"

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_public",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    features = ["allow_starlark_transitions"],
)

# -----------------------------------------------------------------------------
# LiteRT C++ APIs which don't use C API calls to framework.
#
# Visibility: litert_public
# -----------------------------------------------------------------------------

cc_library(
    name = "litert_api_types",
    hdrs = ["litert_api_types.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "litert_any",
    hdrs = ["litert_any.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":litert_api_types",
        ":litert_common",
        ":litert_expected",
        ":litert_macros",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "litert_any_test",
    srcs = ["litert_any_test.cc"],
    linkopts = select({
        "//litert:android": ["-llog"],
        "//conditions:default": [],
    }),
    deps = [
        ":litert_any",
        "//litert/c:litert_any",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_buffer_ref",
    hdrs = ["litert_buffer_ref.h"],
    deps = [
        ":litert_api_types",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "litert_buffer_ref_test",
    srcs = ["litert_buffer_ref_test.cc"],
    deps = [
        ":litert_buffer_ref",
        "//litert/core/util:flatbuffer_tools",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_common",
    hdrs = ["litert_common.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        "//litert/c:litert_common",
    ],
)

cc_library(
    name = "litert_macros",
    hdrs = ["litert_macros.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":litert_api_types",
        ":litert_common",
        ":litert_expected",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/cc/internal:litert_source_location",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_test(
    name = "litert_macros_test",
    srcs = ["litert_macros_test.cc"],
    deps = [
        ":litert_common",
        ":litert_expected",
        ":litert_macros",
        "//litert/c:litert_common",
        "//litert/cc/internal:litert_logging",
        "//litert/test:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_expected",
    hdrs = ["litert_expected.h"],
    compatible_with = get_compatible_with_portable(),
    deps = [
        ":litert_api_types",
        ":litert_common",
        "//litert/c:litert_common",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "litert_expected_test",
    srcs = ["litert_expected_test.cc"],
    deps = [
        ":litert_buffer_ref",
        ":litert_common",
        ":litert_expected",
        "//litert/c:litert_common",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_element_type",
    hdrs = ["litert_element_type.h"],
    deps = [
        "//litert/c:litert_model_types",
        "//litert/cc/internal:litert_detail",
        "//litert/cc/internal:litert_numerics",
    ],
)

cc_test(
    name = "litert_element_type_test",
    srcs = ["litert_element_type_test.cc"],
    deps = [
        ":litert_element_type",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_layout",
    hdrs = ["litert_layout.h"],
    deps = [
        ":litert_api_types",
        ":litert_expected",
        ":litert_macros",
        "//litert/c:litert_layout",
        "//litert/cc/internal:litert_consts",
    ],
)

cc_test(
    name = "litert_layout_test",
    srcs = ["litert_layout_test.cc"],
    deps = [
        ":litert_layout",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_opaque_options",
    hdrs = ["litert_opaque_options.h"],
    deps = [
        ":litert_api_types",
        ":litert_common",
        ":litert_expected",
        ":litert_macros",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options_header",
        "//litert/cc/internal:litert_handle",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "litert_opaque_options_test",
    srcs = ["litert_opaque_options_test.cc"],
    deps = [
        ":litert_common",
        ":litert_expected",
        ":litert_macros",
        ":litert_opaque_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/cc/internal:litert_handle",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_environment_options",
    hdrs = ["litert_environment_options.h"],
    deps = [
        ":litert_any",
        ":litert_api_types",
        ":litert_common",
        ":litert_expected",
        "//litert/c:litert_environment_options_header",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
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
        ":litert_expected",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options",
        "@com_google_googletest//:gtest_main",
    ],
)

# -----------------------------------------------------------------------------
# LiteRT C++ APIs which needs to use (static) C Runtime Framework.
#
# Visibility: litert_cc_users_static_link
# Note: Modules are ordered alphabeticaly.
# -----------------------------------------------------------------------------

cc_library(
    name = "litert_compiled_model",
    hdrs = [":litert_compiled_model.h"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_cc_users_static_link",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_api_types",
        ":litert_buffer_ref",
        ":litert_common",
        ":litert_environment_api",
        ":litert_expected",
        ":litert_layout",
        ":litert_macros",
        ":litert_model_types",
        ":litert_options",
        ":litert_ranked_tensor_type",
        ":litert_tensor_buffer_requirements",
        ":litert_tensor_buffer_types",
        "//litert/c:litert_common",
        "//litert/c:litert_layout",
        "//litert/c:litert_metrics_header",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/cc/internal:litert_consts",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_tensor_buffer_without_registry",
    ],
)

# copybara:uncomment_begin(google-only)
# litert_device_test(
#     name = "litert_compiled_model_google_tensor_test",
#     srcs = ["litert_compiled_model_google_tensor_test.cc"],
#     backend_id = "google_tensor",
#     data = [
#         "//litert/test:testdata/simple_model_npu_google_tensor_precompiled.tflite",
#     ],
#     linkopts = gles_linkopts(),
#     deps = [
#         ":litert_common",
#         ":litert_compiled_model",
#         ":litert_environment",
#         ":litert_environment_options",
#         ":litert_model",
#         ":litert_tensor_buffer",
#         ":litert_tensor_buffer_types",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/log:absl_log",
#         "@com_google_absl//absl/strings:string_view",
#         "@com_google_absl//absl/types:span",
#         "//litert/c:litert_common",
#         "//litert/cc/internal:litert_platform_support",
#         "//litert/test:common",
#         "//litert/test:matchers",
#         "//litert/test:simple_model",
#     ] + select({
#         "//litert:android": [
#             "@ml_drift//ml_drift/gl:egl_environment",
#             "@ml_drift//ml_drift/gl:portable",
#         ],
#         "//conditions:default": [],
#     }),
# )
# copybara:uncomment_end(google-only)

litert_device_test(
    name = "litert_compiled_model_qualcomm_test",
    srcs = ["litert_compiled_model_qualcomm_test.cc"],
    backend_id = "qualcomm",
    data = [
        "//litert/test:testdata/simple_model_qualcomm_sm8650_precompiled.tflite",
    ],
    deps = [
        ":litert_common",
        ":litert_compiled_model",
        ":litert_environment",
        ":litert_environment_options",
        ":litert_tensor_buffer",
        "//litert/c/internal:litert_logging",
        "//litert/test:common",
        "//litert/test:matchers_oss",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/utils:test_utils",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)

# copybara:uncomment_begin(google-only)
#
# cc_test(
#     name = "litert_compiled_model_gpu_test",
#     srcs = [":litert_compiled_model_gpu_test.cc"],
#     data = [
#         "//litert/test:mlir_test_data",
#         "//litert/test:tflite_test_data",
#     ],
#     tags = [
#         "no_oss",
#         "requires-gpu-sm90",  # OpenCL/MIG-compatible
#     ],
#     deps = [
#         ":litert_common",
#         ":litert_compiled_model",
#         ":litert_element_type",
#         ":litert_environment",
#         ":litert_environment_options",
#         ":litert_event",
#         ":litert_expected",
#         ":litert_layout",
#         ":litert_macros",
#         ":litert_options",
#         ":litert_ranked_tensor_type",
#         ":litert_tensor_buffer",
#         ":litert_tensor_buffer_requirements",
#         ":litert_tensor_buffer_types",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/algorithm:container",
#         "@com_google_absl//absl/container:flat_hash_map",
#         "@com_google_absl//absl/log:absl_log",
#         "@com_google_absl//absl/strings:string_view",
#         "@com_google_absl//absl/types:span",
#         "//litert/c:litert_common",
#         "//litert/c:litert_event",
#         "//litert/c:litert_tensor_buffer",
#         "//litert/c:litert_tensor_buffer_types",
#         "//litert/cc/internal:litert_platform_support",
#         "//litert/cc/options:litert_gpu_options",
#         "//litert/runtime:compiled_model",
#         "//litert/test:common",
#         "//litert/test:matchers",
#         "//litert/test:simple_model",
#         "@opencl_headers",
#         "//tflite:framework",
#     ] + select({
#         "//litert:android": [
#             "@ml_drift//ml_drift/cl:cl_device",
#             "@ml_drift//ml_drift/cl:gl_interop",
#             "@ml_drift//ml_drift/cl:opencl_wrapper",
#             "@ml_drift//ml_drift/gl:egl_environment",
#             "@ml_drift//ml_drift/gl:portable",
#             "//litert/runtime/accelerators/gpu:ml_drift_cl_gl_accelerator",  # buildcleaner: keep
#         ],
#         "//litert/build_common:linux_opengl_enabled": [
#             "@ml_drift//ml_drift/cl:cl_device",
#             "@ml_drift//ml_drift/cl:gl_interop",
#             "@ml_drift//ml_drift/cl:opencl_wrapper",
#             "@ml_drift//ml_drift/gl:egl_environment",
#             "@ml_drift//ml_drift/gl:portable",
#             "//litert/runtime/accelerators/gpu:ml_drift_cl_gl_accelerator",  # buildcleaner: keep
#         ],
#         "//conditions:default": [
#             "//litert/runtime/accelerators/gpu:ml_drift_cl_accelerator",  # buildcleaner: keep
#         ],
#     }),
# )
#
# _LITERT_COMPILED_MODEL_GPU_TEST_DATA = [
#     "//litert/test:testdata/constant_output_tensor.tflite",
#     "//litert/test:testdata/simple_add3d_cst_int32.tflite",
#     "//litert/test:testdata/simple_cast_and_add_op.tflite",
#     "//litert/test:testdata/simple_model.tflite",
# ]
#
# litert_device_exec(
#     name = "litert_compiled_model_gpu_device_test",
#     backend_id = "gpu",
#     data = _LITERT_COMPILED_MODEL_GPU_TEST_DATA,
#     target = "//litert/cc:litert_compiled_model_gpu_test",
# )
#
# [
#     litert_device_exec(
#         name = "litert_compiled_model_gpu_device_test_" + suffix,
#         backend_id = "gpu",
#         data = _LITERT_COMPILED_MODEL_GPU_TEST_DATA,
#         dimensions = device,
#         local_suffix = None,
#         target = "//litert/cc:litert_compiled_model_gpu_test",
#     )
#     for suffix, device in LITERT_GPU_ANDROID_DEVICES.items()
# ]
#
# test_suite(
#     name = "litert_compiled_model_gpu_device_tests",
#     tags = [
#         "local",
#         "manual",
#         "no-remote-exec",
#         "no_oss",
#         "nobuilder",
#         "notap",
#     ],
#     tests = [
#         ":litert_compiled_model_gpu_device_test_" + suffix
#         for suffix in LITERT_GPU_ANDROID_DEVICES
#     ],
# )
#
# cc_test(
#     name = "litert_compiled_model_webgpu_test",
#     srcs = [":litert_compiled_model_webgpu_test.cc"],
#     data = ["//litert/test:testdata/simple_model.tflite"],
#     tags = [
#         "no_oss",
#         "requires-gpu-sm90-full",  # Vulkan/WebGPU: no driver on MIG
#     ],
#     deps = [
#         ":litert_buffer_ref",
#         ":litert_common",
#         ":litert_compiled_model",
#         ":litert_environment",
#         ":litert_environment_options",
#         ":litert_expected",
#         ":litert_macros",
#         ":litert_options",
#         ":litert_tensor_buffer",
#         ":litert_tensor_buffer_types",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/debugging:leak_check",
#         "@com_google_absl//absl/log:absl_log",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/types:span",
#         "@dawn//:dawn_headers",
#         "@flatbuffers",
#         "@ml_drift//ml_drift/webgpu:execution_environment",
#         "@ml_drift//ml_drift/webgpu:webgpu_headers",
#         "//litert/cc/internal:scoped_file",
#         "//litert/cc/internal:scoped_weight_source",
#         "//litert/cc/options:litert_gpu_options",
#         "//litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator",  # buildcleaner: keep
#         "//litert/test:common",
#         "//litert/test:matchers",
#         "//litert/test:simple_model",
#         "//tflite/schema:schema_fbs",
#         "//third_party/vulkan_loader",
#     ],
# )
#
# litert_device_exec(
#     name = "litert_compiled_model_webgpu_device_test",
#     backend_id = "gpu",
#     data = ["//litert/test:testdata/simple_model.tflite"],
#     target = ":litert_compiled_model_webgpu_test",
# )
#
# cc_test(
#     name = "litert_compiled_model_vulkan_test",
#     srcs = [":litert_compiled_model_vulkan_test.cc"],
#     data = ["//litert/test:testdata/simple_model.tflite"],
#     tags = [
#         "no_oss",
#         "requires-gpu-sm90-full",  # Vulkan/WebGPU: no driver on MIG
#     ],
#     deps = [
#         ":litert_common",
#         ":litert_compiled_model",
#         ":litert_element_type",
#         ":litert_environment",
#         ":litert_environment_options",
#         ":litert_event",
#         ":litert_expected",
#         ":litert_layout",
#         ":litert_macros",
#         ":litert_model",
#         ":litert_options",
#         ":litert_ranked_tensor_type",
#         ":litert_tensor_buffer",
#         ":litert_tensor_buffer_types",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/debugging:leak_check",
#         "@com_google_absl//absl/log:absl_log",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/types:span",
#         "//litert/c:litert_common",
#         "//litert/c:litert_environment_options",
#         "//litert/c:litert_event",
#         "//litert/c:litert_event_type",
#         "//litert/c:litert_profiler_event",
#         "//litert/c:litert_tensor_buffer_types",
#         "//litert/cc/internal:litert_platform_support",
#         "//litert/cc/options:litert_gpu_options",
#         "//litert/cc/options:litert_runtime_options",
#         "//litert/runtime/accelerators/gpu:ml_drift_vulkan_accelerator",  # buildcleaner: keep
#         "//litert/test:common",
#         "//litert/test:matchers",
#         "//litert/test:simple_model",
#         "@arm_vulkan_ml_dep_vulkan_headers//:vulkan_headers",
#         "//third_party/vulkan_loader",
#     ],
# )
#
# litert_device_exec(
#     name = "litert_compiled_model_vulkan_device_test",
#     backend_id = "gpu",
#     data = ["//litert/test:testdata/simple_model.tflite"],
#     target = ":litert_compiled_model_vulkan_test",
# )
#
# objc_library(
#     name = "litert_compiled_model_metal_test",
#     testonly = True,
#     srcs = [":litert_compiled_model_metal_test.mm"],
#     data = [
#         "//litert/test:testdata/constant_output_tensor.tflite",
#         "//litert/test:testdata/simple_add3d_cst_int32.tflite",
#         "//litert/test:testdata/simple_cast_and_add_op.tflite",
#         "//litert/test:testdata/simple_model.tflite",
#     ],
#     tags = ["nowindows"],
#     deps = [
#         ":litert_common",
#         ":litert_compiled_model",
#         ":litert_environment",
#         ":litert_expected",
#         ":litert_options",
#         "@com_google_absl//absl/log:absl_log",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/types:span",
#         # Dependency placeholder: apple_frameworks Metal,
#         # Dependency placeholder: apple_frameworks XCTest,
#         "//litert/c:litert_common",
#         "//litert/c:litert_environment_options",
#         "//litert/cc/options:litert_gpu_options",
#         "//litert/runtime/accelerators/gpu:ml_drift_metal_accelerator",
#         "//litert/test:common",
#         "//litert/test:matchers",
#         "//litert/test:metal_test_helper",
#         "//litert/test:simple_model",
#     ],
# )
#
# # Should use `--copt=-DCL_DELEGATE_NO_GL` to build for Desktop.
# cc_test(
#     name = "litert_compiled_model_jetgpu_test",
#     srcs = [":litert_compiled_model_jetgpu_test.cc"],
#     data = [
#         "//litert/test:mlir_test_data",
#         "//litert/test:tflite_test_data",
#     ],
#     tags = [
#         "manual",
#         "no_oss",
#         "nofastbuild",
#         "noios",
#         "nolinux",
#         "nomacos",
#         "nowindows",
#         "requires-gpu-sm90",  # OpenCL/MIG-compatible
#     ],
#     deps = [
#         ":litert_common",
#         ":litert_compiled_model",
#         ":litert_element_type",
#         ":litert_environment",
#         ":litert_event",
#         ":litert_expected",
#         ":litert_layout",
#         ":litert_macros",
#         ":litert_model",
#         ":litert_options",
#         ":litert_profiler",
#         ":litert_tensor_buffer",
#         ":litert_tensor_buffer_types",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/container:flat_hash_map",
#         "@com_google_absl//absl/debugging:leak_check",
#         "@com_google_absl//absl/log:absl_log",
#         "@com_google_absl//absl/strings:string_view",
#         "@com_google_absl//absl/types:span",
#         "//litert/c:litert_common",
#         "//litert/c:litert_environment_options",
#         "//litert/c:litert_event",
#         "//litert/c:litert_event_type",
#         "//litert/c:litert_profiler_event",
#         "//litert/c:litert_tensor_buffer",
#         "//litert/c:litert_tensor_buffer_types",
#         "//litert/cc/internal:litert_platform_support",
#         "//litert/cc/options:litert_gpu_options",
#         "//litert/cc/options:litert_runtime_options",
#         "//litert/test:common",
#         "//litert/test:matchers",
#         "//litert/test:simple_model",
#         "@opencl_headers",
#     ] + select({
#         "//litert:android": [
#             "//litert/runtime/accelerators/gpu/google:jet_gpu_accelerator",  # buildcleaner: keep
#         ],
#         "//conditions:default": [],
#     }),
# )
#
# copybara:uncomment_end

cc_library(
    name = "litert_custom_op_kernel",
    hdrs = [":litert_custom_op_kernel.h"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_cc_users_static_link",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_common",
        # copybara:uncomment(internal) ":litert_environment",
        ":litert_expected",
        ":litert_layout",
        # copybara:uncomment(internal) ":litert_macros",
        # copybara:uncomment(internal) ":litert_ranked_tensor_type",
        # copybara:uncomment(internal) ":litert_tensor_buffer_requirements",
        # copybara:uncomment(internal) ":litert_tensor_buffer_types",
        "@com_google_absl//absl/types:span",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_op_kernel",
        "//litert/c:litert_layout",
        # copybara:uncomment(internal) "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_header",
        "//litert/c/internal:litert_logging",
        "//litert/cc/internal:litert_handle",
        # copybara:uncomment(internal) "//litert/cc/internal:litert_runtime_proxy_api",
        "//litert/cc/internal:litert_tensor_buffer_without_registry",
    ],
)

cc_test(
    name = "litert_custom_op_test",
    srcs = ["litert_custom_op_test.cc"],
    data = [
        "//litert/test:testdata/dynamic_string_custom_ops.tflite",
        "//litert/test:testdata/simple_model_custom_op.tflite",
        "//litert/test:testdata/simple_model_custom_op_const_input.tflite",
    ],
    deps = [
        ":litert_buffer_ref",
        ":litert_common",
        ":litert_compiled_model",
        ":litert_custom_op_kernel",
        ":litert_element_type",
        ":litert_environment",
        ":litert_expected",
        ":litert_layout",
        ":litert_macros",
        ":litert_options",
        ":litert_ranked_tensor_type",
        ":litert_string_util",
        ":litert_tensor_buffer",
        ":litert_tensor_buffer_types",
        "//litert/c:litert_tensor_buffer",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/core:filesystem",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_model_custom_op",
        "//tflite:framework",
        "//tflite/c:c_api_opaque",
        "//tflite/c:common",
        "//tflite/kernels:builtin_ops",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "litert_compiled_model_shape_specialization_test",
    srcs = ["litert_compiled_model_shape_specialization_test.cc"],
    data = [
        "//litert/test:testdata/magic_number_composite.tflite",
        "//litert/test:testdata/model_magic_test.tflite",
        "//litert/test:testdata/simple_add_dynamic_shape_signature.tflite",
        "//litert/test:testdata/simple_add_op_qc_v75_precompiled.tflite",
    ],
    deps = [
        ":litert_buffer_ref",
        ":litert_common",
        ":litert_compiled_model",
        ":litert_element_type",
        ":litert_environment",
        ":litert_environment_options",
        ":litert_expected",
        ":litert_layout",
        ":litert_macros",
        ":litert_options",
        ":litert_ranked_tensor_type",
        ":litert_tensor_buffer",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options",
        "//litert/test:common",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

gms_litert_cc_test(
    name = "litert_compiled_model_test",
    srcs = ["litert_compiled_model_test.cc"],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/test:tflite_test_data",
        "//litert/vendors/examples:example_plugin_so",
    ],
    gms_deps = litert_compiled_model_test_gms_deps(),
    deps = [
        ":litert_api_types",
        ":litert_buffer_ref",
        ":litert_common",
        ":litert_compiled_model",
        ":litert_element_type",
        ":litert_environment_api",
        ":litert_environment_options",
        ":litert_expected",
        ":litert_layout",
        ":litert_model_api",
        ":litert_model_types",
        ":litert_options",
        ":litert_ranked_tensor_type",
        ":litert_string_util",
        ":litert_tensor_buffer",
        ":litert_tensor_buffer_requirements",
        ":litert_tensor_buffer_types",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_compiled_model",
        "//litert/c:litert_environment_options",
        "//litert/c:litert_model",
        "//litert/c:litert_opaque_options_header",
        "//litert/c:litert_options",
        "//litert/c:litert_tensor_buffer",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/c/options:litert_runtime_options",
        "//litert/cc/internal:litert_consts",
        "//litert/cc/options:litert_runtime_options",
        "//litert/compiler/plugin:compiler_plugin",
        "//litert/core:environment",
        "//litert/core:filesystem",
        "//litert/core:options",
        "//litert/core/cache:compilation_cache",
        "//litert/core/model",
        "//litert/runtime:compiled_model",
        "//litert/runtime:external_litert_buffer_context",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_model",
        "//tflite:framework",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_library(
    name = "litert_string_util",
    hdrs = ["litert_string_util.h"],
    deps = [
        ":litert_api_types",
        ":litert_element_type",
        ":litert_environment_api",
        ":litert_expected",
        ":litert_layout",
        ":litert_macros",
        ":litert_ranked_tensor_type",
        ":litert_tensor_buffer",
        ":litert_tensor_buffer_types",
    ],
)

cc_test(
    name = "litert_string_util_test",
    srcs = ["litert_string_util_test.cc"],
    deps = [
        ":litert_element_type",
        ":litert_environment",
        ":litert_string_util",
        ":litert_tensor_buffer",
        "//litert/test:common",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

# This target provides no definition for `GetLiteRtRuntimeBuiltin`.
# Apps that depend on this target will need to also depend on
# `:litert_environment` or `:litert_environment_no_runtime`.
cc_library_with_testonly_vis(
    name = "litert_environment_api",
    hdrs = ["litert_environment.h"],
    vis = ["//visibility:public"],
    deps = [
        ":litert_any",
        ":litert_api_types",
        ":litert_common",
        ":litert_environment_options",
        ":litert_expected",
        ":litert_macros",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/c/internal:litert_logging",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_runtime_proxy_api",
        "@com_google_absl//absl/types:span",
    ],
)

# This target provides a definition for `GetLiteRtRuntimeBuiltin`;
# by default, it statically links the LiteRT runtime into the client,
# but this is configurable at build time via build flags:
#
#     --define=litert_runtime_link_mode=static
#         (The default.)
#         Runtime will be linked statically into the client.
#     --define=litert_runtime_link_mode=dynamic
#         Runtime will be loaded dynamically from the LiteRT dynamic library
#         (e.g. libLiteRt.so).
#     --define=litert_runtime_link_mode=none
#         No runtime linked; client must provide a runtime via the
#         environment options (e.g. using LiteRT in Play services).
cc_library_with_testonly_vis(
    name = "litert_environment",
    hdrs = ["litert_environment.h"],
    tags = ["keep_dep"],
    vis = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_cc_users_static_link",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_any",
        ":litert_api_types",
        ":litert_common",
        ":litert_environment_options",
        ":litert_expected",
        ":litert_macros",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options",
        "//litert/c/internal:litert_logging",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_runtime_proxy",  # buildcleaner: keep
        "//litert/cc/internal:litert_runtime_proxy_api",
        "@com_google_absl//absl/types:span",
    ],
)

# This target provides a definition for `GetLiteRtRuntimeBuiltin` that
# does not link the LiteRT runtime into the client.  The client must obtain the
# runtime from elsewhere, e.g. from Play services, and provide it via the
# environment options.
cc_library(
    name = "litert_environment_no_runtime",
    hdrs = ["litert_environment.h"],
    tags = ["keep_dep"],
    deps = [
        ":litert_any",
        ":litert_api_types",
        ":litert_common",
        ":litert_environment_options",
        ":litert_expected",
        ":litert_macros",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_builtin_none",  # buildcleaner: keep
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_runtime_proxy_api",
        "@com_google_absl//absl/types:span",
    ],
)

# Flavor aliases for CC environment
cc_test(
    name = "litert_environment_test",
    srcs = ["litert_environment_test.cc"],
    linkopts = select({
        "//litert:android": ["-llog"],
        "//conditions:default": [],
    }),
    deps = [
        ":litert_any",
        ":litert_common",
        ":litert_compiled_model",
        ":litert_environment",
        ":litert_environment_options",
        ":litert_expected",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment",
        "//litert/c:litert_environment_options",
        "//litert/c/internal:litert_accelerator_def",
        "//litert/c/internal:litert_runtime_builtin_header",
        "//litert/c/internal:litert_runtime_builtin_static",
        "//litert/c/internal:litert_runtime_c_api",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_runtime_proxy_api",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_model",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_event",
    hdrs = [":litert_event.h"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_cc_users_static_link",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_environment_api",
        ":litert_expected",
        ":litert_macros",
        "//litert/c:litert_common",
        "//litert/c:litert_event_type",
        "//litert/c:litert_gl_types",
        "//litert/c:litert_opencl_types",
        "//litert/c:litert_profiler_event",
        "//litert/cc/internal:litert_handle",
    ],
)

cc_test(
    name = "litert_event_test",
    srcs = ["litert_event_test.cc"],
    linkopts = litert_android_linkopts() + gles_linkopts(),
    deps = [
        ":litert_environment",
        ":litert_event",
        "//litert/c:litert_event_type",
        "//litert/cc/internal:litert_platform_support",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_device_exec(
    name = "litert_event_device_test",
    backend_id = "cpu",
    data = [],
    target = ":litert_event_test",
)

cc_library(
    name = "litert_model_types",
    hdrs = ["litert_model_types.h"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_public",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_api_types",
        ":litert_common",
        ":litert_element_type",
        ":litert_expected",
        ":litert_macros",
        ":litert_ranked_tensor_type",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "@com_google_absl//absl/strings:string_view",
    ],
)

# This target provides no definition for `GetLiteRtRuntimeBuiltin`.
# Apps that depend on this target must also depend on
# `:litert_environment` or `:litert_environment_no_runtime`, and must not call
# the deprecated `Model::CreateFromFile`/`Model::CreateFromBuffer` overloads
# that omit an `Environment` argument.
cc_library(
    name = "litert_model_api",
    hdrs = [":litert_model.h"],
    defines = select({
        "//litert:litert_runtime_link_mode_dynamic": ["LITERT_DYNAMIC_RUNTIME"],
        "//conditions:default": [],
    }),
    tags = ["avoid_dep"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_cc_users_static_link",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_api_types",
        ":litert_buffer_ref",
        ":litert_common",
        ":litert_element_type",
        ":litert_environment_api",
        ":litert_expected",
        ":litert_macros",
        ":litert_model_types",
        ":litert_ranked_tensor_type",
        "//litert/c:litert_common",
        "//litert/c:litert_model",
        "//litert/c:litert_model_types",
        "//litert/cc/internal:litert_consts",
        "//litert/cc/internal:litert_detail",
        "//litert/cc/internal:litert_handle",
        "//litert/core/model:model_load",
        "//tflite/converter:allocation",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "litert_model",
    hdrs = [":litert_model.h"],
    defines = select({
        "//litert:litert_runtime_link_mode_dynamic": ["LITERT_DYNAMIC_RUNTIME"],
        "//conditions:default": [],
    }),
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_cc_users_static_link",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_api_types",
        ":litert_buffer_ref",
        ":litert_common",
        ":litert_element_type",
        ":litert_environment",
        ":litert_expected",
        ":litert_macros",
        ":litert_model_types",
        ":litert_ranked_tensor_type",
        "//litert/c:litert_common",
        "//litert/c:litert_model",
        "//litert/c:litert_model_types",
        "//litert/cc/internal:litert_consts",
        "//litert/cc/internal:litert_detail",
        "//litert/cc/internal:litert_handle",
        "//litert/core/model:model_load",
        "//tflite/converter:allocation",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "litert_ranked_tensor_type",
    hdrs = ["litert_ranked_tensor_type.h"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_public",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_api_types",
        ":litert_common",
        ":litert_element_type",
        ":litert_expected",
        ":litert_layout",
        ":litert_macros",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "litert_ranked_tensor_type_test",
    srcs = ["litert_ranked_tensor_type_test.cc"],
    deps = [
        ":litert_element_type",
        ":litert_layout",
        ":litert_ranked_tensor_type",
        "//litert/c:litert_model_types",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "litert_model_test",
    srcs = ["litert_model_test.cc"],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/test:tflite_test_data",
    ],
    defines = select({
        "//litert:litert_runtime_link_mode_dynamic": ["LITERT_DYNAMIC_RUNTIME"],
        "//conditions:default": [],
    }),
    deps = [
        ":litert_element_type",
        ":litert_layout",
        ":litert_model",
        ":litert_model_types",
        ":litert_ranked_tensor_type",
        "//litert/c:litert_common",
        "//litert/c:litert_layout",
        "//litert/cc/internal:litert_extended_model",
        "//litert/cc/internal:scoped_file",
        "//litert/core/model",
        "//litert/test:common",
        "//litert/test:load_test_model",
        "//litert/test:matchers",
        "//tflite/converter:allocation",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_tensor_buffer_requirements",
    hdrs = [":litert_tensor_buffer_requirements.h"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_public",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_api_types",
        ":litert_common",
        ":litert_expected",
        ":litert_tensor_buffer_types",
        "//litert/c/internal:litert_logging",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "litert_tensor_buffer_requirements_test",
    srcs = ["litert_tensor_buffer_requirements_test.cc"],
    deps = [
        ":litert_tensor_buffer_requirements",
        ":litert_tensor_buffer_types",
        "//litert/c:litert_common",
        "//litert/c:litert_environment",  # buildcleaner: keep
        "//litert/c:litert_tensor_buffer",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/cc/internal:litert_handle",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_tensor_buffer",
    hdrs = ["litert_tensor_buffer.h"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_cc_users_static_link",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_api_types",
        ":litert_common",
        ":litert_environment_api",
        ":litert_event",
        ":litert_expected",
        ":litert_macros",
        ":litert_ranked_tensor_type",
        ":litert_tensor_buffer_requirements",
        ":litert_tensor_buffer_types",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_gl_types",
        "//litert/c:litert_model_types",
        "//litert/c:litert_opencl_types",
        "//litert/c:litert_tensor_buffer_header",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c:litert_webgpu_types",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_tensor_buffer_without_registry",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/types:span",
    ] + select({
        # In dynamic/none mode, the registry implementation comes from the
        # LiteRT runtime shared library. Linking it statically would duplicate
        # LiteRtRegisterTensorBufferHandlers in the binary, which can interpose
        # the runtime's own calls.
        "//litert:litert_runtime_link_mode_dynamic": [],
        "//litert:litert_runtime_link_mode_none": [],
        "//conditions:default": [
            "//litert/c/internal:litert_tensor_buffer_registry",  # buildcleaner: keep
        ],
    }),
)

cc_test(
    name = "litert_options_test",
    srcs = ["litert_options_test.cc"],
    deps = [
        ":litert_common",
        ":litert_environment",
        ":litert_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/cc/internal:scoped_file",
        "//litert/cc/internal:scoped_weight_source",
        "//litert/cc/options:litert_concrete_options_base",
        "//litert/cc/options:litert_cpu_options",
        "//litert/cc/options:litert_gpu_options",
        "//litert/core:options",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

# copybara:uncomment_begin(google-only)
# cc_test(
#     name = "litert_tensor_buffer_test",
#     srcs = ["litert_tensor_buffer_test.cc"],
#     linkopts = litert_android_linkopts(),
#     deps = [
#         ":litert_common",
#         ":litert_element_type",
#         ":litert_environment",
#         ":litert_environment_options",
#         ":litert_event",
#         ":litert_expected",
#         ":litert_layout",
#         ":litert_macros",
#         ":litert_model",
#         ":litert_ranked_tensor_type",
#         ":litert_tensor_buffer",
#         ":litert_tensor_buffer_requirements",
#         ":litert_tensor_buffer_types",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/debugging:leak_check",
#         "@com_google_absl//absl/log:absl_check",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/types:span",
#         "@ml_drift//ml_drift/cl:buffer",
#         "@ml_drift//ml_drift/cl:cl_command_queue",
#         "@ml_drift//ml_drift/cl:cl_context",
#         "@ml_drift//ml_drift/cl:cl_device",
#         "@ml_drift//ml_drift/cl:opencl_wrapper",
#         "//litert/c:litert_common",
#         "//litert/c:litert_custom_tensor_buffer",
#         "//litert/c:litert_environment",
#         "//litert/c:litert_environment_options",
#         "//litert/c:litert_model_types",
#         "//litert/c:litert_tensor_buffer",
#         "//litert/c:litert_tensor_buffer_types",
#         "//litert/c/internal:litert_tensor_buffer_registry",
#         "//litert/cc/internal:litert_handle",
#         "//litert/cc/internal:litert_platform_support",
#         "//litert/runtime:tensor_buffer",
#         "//litert/test:matchers",
#         "@opencl_headers",
#     ] + select({
#         "//litert:android": [
#             "@ml_drift//ml_drift/cl:gl_interop",
#             "@ml_drift//ml_drift/gl:egl_environment",
#         ],
#         "//litert/build_common:linux_opengl_enabled": [
#             "@ml_drift//ml_drift/cl:gl_interop",
#             "@ml_drift//ml_drift/gl:egl_environment",
#         ],
#         "//conditions:default": [],
#     }),
# )
#
# litert_device_exec(
#     name = "litert_tensor_buffer_device_test",
#     backend_id = "cpu",
#     data = [],
#     target = ":litert_tensor_buffer_test",
# )
# copybara:uncomment_end(google-only)

cc_library_with_testonly_vis(
    name = "litert_options",
    hdrs = ["litert_options.h"],
    vis = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_cc_users_static_link",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_api_types",
        ":litert_common",
        ":litert_custom_op_kernel",
        ":litert_environment_api",
        ":litert_expected",
        ":litert_macros",
        ":litert_opaque_options",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_op_kernel",
        "//litert/c/internal:litert_logging",
        "//litert/c/options:litert_compiler_options",
        "//litert/c/options:litert_cpu_options",
        "//litert/c/options:litert_google_tensor_options",
        "//litert/c/options:litert_gpu_options",
        "//litert/c/options:litert_intel_openvino_options",
        "//litert/c/options:litert_mediatek_options",
        "//litert/c/options:litert_qualcomm_options",
        "//litert/c/options:litert_runtime_options",
        "//litert/c/options:litert_samsung_options",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_runtime_proxy_api",
        "//litert/cc/internal:scoped_file",
        "//litert/cc/internal:scoped_weight_source",
        "//litert/cc/options:litert_compiler_options",
        "//litert/cc/options:litert_concrete_options_base",
        "//litert/cc/options:litert_cpu_options",
        "//litert/cc/options:litert_google_tensor_options",
        "//litert/cc/options:litert_gpu_options",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/cc/options:litert_mediatek_options",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/cc/options:litert_runtime_options",
        "//litert/cc/options:litert_samsung_options",
        "//litert/core:options",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "litert_profiler_test",
    srcs = ["litert_profiler_test.cc"],
    data = [
        "//litert/test:tflite_test_data",
    ],
    deps = [
        ":litert_compiled_model",
        ":litert_environment",
        ":litert_options",
        "//litert/cc/internal:litert_compiled_model_next",
        "//litert/test:common",
        "//litert/test:simple_model",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_profiler",
    hdrs = [":litert_profiler.h"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_cc_users_static_link",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_expected",
        ":litert_macros",
        "//litert/c:litert_common",
        "//litert/c:litert_profiler",
        "//litert/c:litert_profiler_event",
        "//litert/cc/internal:litert_handle",
    ],
)

objc_library(
    name = "LitertTensorBufferTestLibrary",
    testonly = True,
    srcs = ["litert_tensor_buffer_test.mm"],
    data = [
        "//litert/test:testdata/simple_model.tflite",
    ],
    tags = ["objc"],
    deps = [
        ":litert_compiled_model",
        ":litert_environment",
        ":litert_environment_options",
        ":litert_event",
        ":litert_expected",
        ":litert_layout",
        ":litert_macros",
        ":litert_tensor_buffer",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_platform_support",
        "//litert/runtime/accelerators/gpu:ml_drift_metal_accelerator",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:metal_test_helper",
        "//litert/test:simple_model",
        # Dependency placeholder: apple_frameworks Metal,
        # Dependency placeholder: apple_frameworks XCTest,
    ],
)

ios_unit_test(
    name = "litert_tensor_buffer_test_cc_ios",
    minimum_os_version = LITERT_MIN_IOS_VERSION,
    runner = "@build_bazel_rules_apple//apple/testing/default_runner:ios_default_runner",
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [":LitertTensorBufferTestLibrary"],
)

ios_unit_test(
    name = "litert_compiled_model_metal_test_cc_ios",
    minimum_os_version = LITERT_MIN_IOS_VERSION,
    runner = "@build_bazel_rules_apple//apple/testing/default_runner:ios_default_runner",
    tags = [
        "manual",
        "notap",
    ],
    deps = [":litert_compiled_model_metal_test"],
)

cc_library(
    name = "litert_tensor_buffer_types",
    hdrs = ["litert_tensor_buffer_types.h"],
    deps = [
        "//litert/c:litert_tensor_buffer_types",
        "//litert/cc/internal:litert_tensor_buffer_utils",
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
        "litert_any.h",
        "litert_api_types.h",
        "litert_buffer_ref.h",
        "litert_common.h",
        "litert_compiled_model.h",
        "litert_custom_op_kernel.h",
        "litert_element_type.h",
        "litert_environment.h",
        "litert_environment_options.h",
        "litert_event.h",
        "litert_expected.h",
        "litert_layout.h",
        "litert_macros.h",
        "litert_model.h",
        "litert_model_types.h",
        "litert_opaque_options.h",
        "litert_options.h",
        "litert_profiler.h",
        "litert_ranked_tensor_type.h",
        "litert_string_util.h",
        "litert_tensor_buffer.h",
        "litert_tensor_buffer_requirements.h",
        "litert_tensor_buffer_types.h",
    ],
    visibility = ["//litert/cc_sdk:__pkg__"],
)
# lint ThenChange(litert/cc_sdk/litert_cc_sdk_hdrs.txt, litert/cc_sdk/litert_cc_sdk_srcs.txt)
