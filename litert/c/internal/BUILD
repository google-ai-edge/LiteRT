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

# copybara:uncomment_begin(google-only)
# load("@rules_cc//cc:cc_library.bzl", "cc_library")
# load("@rules_cc//cc:cc_test.bzl", "cc_test")
#
# copybara:uncomment_end
load(
    "//litert/build_common:litert_build_defs.bzl",
    "litert_c_api_library",
)
load(
    "//litert/build_common:special_rule.bzl",
    "friends_of_litert_runtime_builtin_static",
    "get_compatible_with_portable",
    "litert_jni_friends",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert/c:__subpackages__",
        # "//litert/cc:__subpackages__",
        # "//litert/integration_test:__pkg__",
        # "//litert/test:__subpackages__",
        # "//litert/runtime:__pkg__",
        # "//litert/runtime/accelerators:__subpackages__",
        # "//litert/runtime/dispatch:__subpackages__",
        # "//litert/vendors:__subpackages__",
        # "//litert/kotlin:__subpackages__",
        # "//litert/rust:__subpackages__",
        # "//ml_drift_delegate/delegate:__subpackages__",
        # "//third_party/odml/infra/ml_drift_delegate:__subpackages__",
        # "//weight_loader:__subpackages__",
        # "//third_party/odml/litert_lm/runtime/executor:__pkg__",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
)

cc_library(
    name = "litert_scheduling_info",
    hdrs = ["litert_scheduling_info.h"],
    compatible_with = get_compatible_with_portable(),
    visibility = [
        "//visibility:public",
    ],
)

cc_library(
    name = "litert_abi_header",
    hdrs = ["litert_abi_header.h"],
    compatible_with = get_compatible_with_portable(),
    visibility = [
        "//visibility:public",
    ],
)

cc_test(
    name = "litert_abi_header_test",
    srcs = ["litert_abi_header_test.cc"],
    deps = [
        ":litert_abi_header",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_weight_stream_sources",
    hdrs = ["litert_weight_stream_sources.h"],
    deps = [":litert_abi_header"],
)

cc_library(
    name = "litert_options_helper",
    hdrs = ["litert_options_helper.h"],
    deps = [
        "@com_google_absl//absl/strings:string_view",
    ],
)

litert_c_api_library(
    name = "litert_accelerator",
    srcs = ["litert_accelerator.cc"],
    hdrs = ["litert_accelerator.h"],
    header_kwargs = {"compatible_with": get_compatible_with_portable()},
    impl_deps = [
        "//litert/cc:litert_common",
        "//litert/cc:litert_expected",
        "//litert/core:environment",
        "//litert/runtime:accelerator",
    ],
    deps = [
        "//litert/c:litert_common",
    ],
)

cc_test(
    name = "litert_accelerator_test",
    srcs = ["litert_accelerator_test.cc"],
    deps = [
        ":litert_accelerator",
        ":litert_accelerator_registration",
        "//litert/c:litert_common",
        "//litert/c:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/runtime:accelerator",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_accelerator_def",
    hdrs = ["litert_accelerator_def.h"],
    visibility = ["//litert:litert_internal_users"],
    deps = [
        ":litert_abi_header",
        ":litert_custom_tensor_buffer_handlers_def",
        ":litert_runtime_context_header",
        "//litert/c:litert_common",
    ],
)

cc_library(
    name = "litert_custom_tensor_buffer_handlers_def",
    hdrs = ["litert_custom_tensor_buffer_handlers_def.h"],
    deps = [
        ":litert_abi_header",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_tensor_buffer_types",
    ],
)

cc_library(
    name = "litert_compiler_context_header",
    hdrs = ["litert_compiler_context.h"],
    visibility = [
        "//litert/cc:__subpackages__",
        "//litert/compiler:__subpackages__",
        "//litert/vendors:__subpackages__",
    ],
    deps = [
        ":litert_abi_header",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
    ],
)

cc_library(
    name = "litert_compiler_context",
    srcs = ["litert_compiler_context.cc"],
    hdrs = ["litert_compiler_context.h"],
    visibility = ["//litert:litert_internal_users"],
    deps = [
        ":litert_abi_header",
        "//litert/c:litert_any",
        "//litert/c:litert_builder_impl",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_impl",
        "//litert/c:litert_model_impl",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c:litert_op_options_impl",
        "//litert/c:litert_opaque_options_impl",
        "//litert/c:litert_options_impl",
        "//litert/core/model",
    ],
)

cc_library(
    name = "litert_compiler_context_testonly",
    testonly = 1,
    hdrs = ["litert_compiler_context.h"],
    visibility = ["//litert:litert_public"],
    deps = [
        ":litert_abi_header",
        ":litert_compiler_context",
        "//litert/c:litert_any",
        "//litert/c:litert_builder",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options",
        "//litert/c:litert_model",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c:litert_op_options",
        "//litert/c:litert_opaque_options",
        "//litert/c:litert_options",
    ],
)

cc_test(
    name = "litert_compiler_context_test",
    srcs = ["litert_compiler_context_test.cc"],
    deps = [
        ":litert_abi_header",
        ":litert_compiler_context",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/core/model",
        "//litert/core/util:flatbuffer_tools",
        "//litert/test:matchers",
        "//tflite/converter/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_runtime_context_header",
    hdrs = ["litert_runtime_context.h"],
    deps = [
        ":litert_abi_header",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_event_type",
        "//litert/c:litert_gl_types",
        "//litert/c:litert_metrics_header",
        "//litert/c:litert_model_types",
        "//litert/c:litert_opencl_types",
        "//litert/c:litert_tensor_buffer_types",
        "//tflite/c:c_api_types",
    ],
)

cc_library(
    name = "litert_tflite_context_info",
    srcs = ["litert_tflite_context_info.cc"],
    hdrs = ["litert_tflite_context_info.h"],
    deps = [
        "//litert/c:litert_common",
        "//tflite/core:framework",
        "//tflite/c:common",
    ],
)

cc_test(
    name = "litert_tflite_context_info_test",
    srcs = ["litert_tflite_context_info_test.cc"],
    deps = [
        ":litert_abi_header",
        ":litert_runtime_context_testonly",
        ":litert_tflite_context_info",
        "//litert/c:litert_common",
        "//tflite/core:framework",
        "//tflite/c:common",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_runtime_context",
    srcs = ["litert_runtime_context.cc"],
    hdrs = ["litert_runtime_context.h"],
    visibility = [
        # copybara:uncomment(oss litert_lm) "//third_party/odml/infra/ml_drift_delegate:__subpackages__",
        "//litert/runtime:__pkg__",
        "//litert/vendors:__subpackages__",
        "//weight_loader:__subpackages__",
    ],
    deps = [
        ":litert_abi_header",
        ":litert_delegate_wrapper",
        ":litert_external_litert_buffer_context",
        ":litert_tflite_context_info",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_header",
        "//litert/c:litert_environment_options",
        "//litert/c:litert_event",
        "//litert/c:litert_event_type",
        "//litert/c:litert_gl_types",
        "//litert/c:litert_metrics",
        "//litert/c:litert_model_types",
        "//litert/c:litert_opaque_options",
        "//litert/c:litert_opencl_types",
        "//litert/c:litert_options",
        "//litert/c:litert_tensor_buffer_header",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/options:litert_gpu_options",
        "//litert/c/options:litert_webnn_options",
        "//tflite/c:c_api_types",
        "//tflite/c:common",
    ],
)

cc_library(
    name = "litert_runtime_context_testonly",
    testonly = 1,
    hdrs = ["litert_runtime_context.h"],
    deps = [
        ":litert_abi_header",
        ":litert_runtime_context",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_event_type",
        "//litert/c:litert_gl_types",
        "//litert/c:litert_metrics_header",
        "//litert/c:litert_model_types",
        "//litert/c:litert_opencl_types",
        "//litert/c:litert_tensor_buffer_types",
        "//tflite/c:c_api_types",
    ],
)

cc_library(
    name = "litert_accelerator_registration",
    srcs = ["litert_accelerator_registration.cc"],
    hdrs = ["litert_accelerator_registration.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_metrics",
        "//litert/c:litert_opaque_options",
        "//litert/c:litert_profiler_types",
        "//litert/cc:litert_common",
        "//litert/cc:litert_expected",
        "//litert/core:environment",
        "//litert/runtime:accelerator",
        "//litert/runtime:accelerator_registry",
    ],
    # Keep the symbols in libLiteRt.dylib.
    alwayslink = 1,
)

cc_test(
    name = "litert_accelerator_registration_test",
    srcs = ["litert_accelerator_registration_test.cc"],
    deps = [
        ":litert_accelerator_registration",
        ":litert_runtime_context",
        "//litert/c:litert_common",
        "//litert/c:litert_environment",
        "//litert/c:litert_opaque_options",
        "//litert/runtime:accelerator",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_dispatch_delegate",
    hdrs = ["litert_dispatch_delegate.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options",
        "//litert/c:litert_metrics",
        "//litert/c:litert_profiler_types",
        "//litert/runtime/dispatch:dispatch_delegate",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//tflite/c:c_api",
        "//tflite/c:c_api_opaque",
        "//tflite/c:c_api_types",
        "//tflite/c:common",
        "//tflite/delegates/utils:simple_opaque_delegate",
    ],
)

cc_library(
    name = "litert_tensor_buffer_registry",
    srcs = ["litert_tensor_buffer_registry.cc"],
    hdrs = ["litert_tensor_buffer_registry.h"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//third_party/odml/infra/ml_drift_delegate:__subpackages__",
        # "//litert/c:__subpackages__",
        # "//litert/cc:__subpackages__",
        # "//litert/runtime:__subpackages__",
        # "//litert/kotlin:__subpackages__",
        # "//weight_loader:__subpackages__",
        # "//third_party/odml/litert_lm/runtime/executor:__pkg__",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_abi_header",
        ":litert_custom_tensor_buffer_handlers_def",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/cc:litert_macros",
        "//litert/core:environment",
        "//litert/runtime:tensor_buffer_registry",
    ],
    # Keep the symbols in libLiteRt.dylib.
    alwayslink = 1,
)

cc_library(
    name = "litert_tensor_buffer_registry_header",
    hdrs = ["litert_tensor_buffer_registry.h"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert/c:__subpackages__",
        # "//litert/cc:__subpackages__",
        # "//litert/runtime:__subpackages__",
        # "//litert/kotlin:__subpackages__",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_custom_tensor_buffer_handlers_def",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_tensor_buffer_types",
    ],
)

# Collection of headers for dispatch APIs.
# Warning: Do not use this target to include common C API headers. Use individual targets instead.
cc_library(
    name = "litert_dispatch_headers",
    hdrs = [
        # Internal C API headers.
        ":litert_abi_header.h",
        ":litert_accelerator.h",
        ":litert_runtime_context.h",
        ":litert_accelerator_registration.h",
        ":litert_custom_tensor_buffer_handlers_def.h",
        ":litert_dispatch_delegate.h",
        ":litert_external_litert_buffer_context.h",
        ":litert_tensor_buffer_registry.h",
        "//litert/c:litert_any.h",
        "//litert/c:litert_common.h",
        "//litert/c:litert_compiled_model.h",
        "//litert/c:litert_custom_tensor_buffer.h",
        "//litert/c:litert_custom_op_kernel.h",
        "//litert/c:litert_environment.h",
        "//litert/c:litert_environment_options.h",
        "//litert/c:litert_event.h",
        "//litert/c:litert_event_type.h",
        "//litert/c:litert_gl_types.h",
        "//litert/c:litert_layout.h",
        "//litert/c:litert_metrics.h",
        "//litert/c:litert_profiler_types.h",
        "//litert/c:litert_model_types.h",
        "//litert/c:litert_op_code.h",
        "//litert/c:litert_op_options.h",
        "//litert/c:litert_op_resolver.h",
        "//litert/c:litert_opaque_options.h",
        "//litert/c:litert_opencl_types.h",
        "//litert/c:litert_options.h",
        "//litert/c:litert_platform_support.h",
        "//litert/c:litert_tensor_buffer.h",
        "//litert/c:litert_tensor_buffer_requirements.h",
        "//litert/c:litert_tensor_buffer_types.h",
        "//litert/c:litert_webgpu_types.h",
        # Needed for litert/c/litert_op_code.h
        "//tflite:builtin_ops.h",
        # Needed for litert/c/litert_model.h
        "//tflite/c:tensorflowlite_c_api_hdrs_filegroup",
        "//tflite/c:tensorflowlite_c_impl_hdrs_filegroup",
    ],  # Export all header files (.h) in this directory
    visibility = [
        "//litert/runtime:__pkg__",  # Temporaray only for metal_memory
        "//litert/runtime/dispatch:__pkg__",
        "//litert/vendors/c:__pkg__",
    ],
    deps = [
        ":litert_scheduling_info",
        "//litert/build_common:build_config",
        "//tflite/core/api",
        "//tflite/profiling:memory_info",
        "@com_google_absl//absl/types:span",
        "@opencl_headers",
    ],
)

cc_library(
    name = "litert_external_litert_buffer_context",
    srcs = ["litert_external_litert_buffer_context.cc"],
    hdrs = ["litert_external_litert_buffer_context.h"],
    # copybara:uncomment_begin(oss litert_lm)
    # visibility = [
    # "//litert:__subpackages__",
    # "//third_party/odml/litert_lm/runtime/executor:__pkg__",
    # ],
    # copybara:uncomment_end
    deps = [
        ":litert_dispatch_headers",
        "//litert/c:litert_common",
        "//litert/cc:litert_macros",
        "//litert/runtime:external_litert_buffer_context",
        "//tflite/c:common",
    ],
    alwayslink = 1,
)

# This target has deliberately limited visibility:
# it is exposed only to the LiteRT runtime implementation, and in
# particular to LiteRT runtime's built-in accelerator implementations that are
# implemented using TF Lite delegates.
# It should not be made visible elsewhere, to avoid exposing the dependency on
# the TF Lite API.
cc_library(
    name = "litert_delegate_wrapper",
    srcs = ["litert_delegate_wrapper.cc"],
    hdrs = ["litert_delegate_wrapper.h"],
    visibility = [
        "//litert/runtime:__pkg__",
        "//litert/runtime/accelerators:__subpackages__",
    ],
    deps = [
        "//litert/c:litert_common",
        "//tflite/c:common",
        "//tflite/core/api",
    ],
)

cc_library(
    name = "litert_logging",
    srcs = ["litert_logging.cc"],
    hdrs = ["litert_logging.h"],
    compatible_with = get_compatible_with_portable(),
    linkopts = select({
        "//litert:android": ["-llog"],
        "//conditions:default": [],
    }),
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//third_party/clpeak:__pkg__",
        # "@mediapipe//mediapipe/tasks/web/genai:__subpackages__",
        # "//litert:__subpackages__",
        # "//ml_drift_delegate:__subpackages__",
        # "//weight_loader:__pkg__",
        # "//third_party/odml/litert_lm/c:__pkg__",
        # "//third_party/odml/infra/ml_drift_delegate:__pkg__",
        # "//third_party/odml/infra/fabric:__subpackages__",
        # "//third_party/odml/litert_lm:__subpackages__",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        "//litert/c:litert_common",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "litert_logging_helper",
    srcs = ["litert_logging_helper.cc"],
    hdrs = ["litert_logging_helper.h"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert/runtime/accelerators/gpu:__pkg__",
        # "//litert/vendors:__subpackages__",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_logging",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
    ],
)

cc_library(
    name = "litert_logging_helper_with_runtime_context",
    srcs = ["litert_logging_helper_with_runtime_context.cc"],
    hdrs = ["litert_logging_helper_with_runtime_context.h"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert/runtime/accelerators/gpu:__pkg__",
        # "//litert/vendors:__subpackages__",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        ":litert_logging",
        ":litert_runtime_context_header",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
    ],
)

cc_library(
    name = "litert_logging_helper_with_compiler_context",
    srcs = ["litert_logging_helper_with_compiler_context.cc"],
    hdrs = ["litert_logging_helper_with_compiler_context.h"],
    visibility = [
        "//litert/runtime/accelerators/gpu:__pkg__",
        "//litert/vendors:__subpackages__",
    ],
    deps = [
        ":litert_compiler_context_header",
        ":litert_logging",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
    ],
)

cc_test(
    name = "litert_logging_test",
    srcs = ["litert_logging_test.cc"],
    deps = [
        ":litert_logging",
        "//litert/c:litert_common",
        "//litert/test:matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

# TODO(b/475253455): ensure that all types used in the API are opaque types.
# This target should NOT introduce any dependency on the runtime implementation.
cc_library(
    name = "litert_runtime_c_api",
    hdrs = ["litert_runtime_c_api.h"],
    compatible_with = get_compatible_with_portable(),
    visibility = [
        "//litert:litert_friends",
        "//litert/c:__pkg__",
        "//litert/cc:__pkg__",
        "//litert/cc/internal:__pkg__",
    ],
    deps = [
        ":litert_accelerator_header",
        ":litert_scheduling_info",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_op_kernel",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_event_type",
        "//litert/c:litert_gl_types",
        "//litert/c:litert_layout",
        "//litert/c:litert_metrics_header",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_resolver",
        "//litert/c:litert_opaque_options_header",
        "//litert/c:litert_opencl_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c:litert_webgpu_types",
    ],
)

cc_library(
    name = "litert_runtime_api_export",
    srcs = ["litert_runtime_api_export.cc"],
    hdrs = ["litert_runtime_api_export.h"],
    local_defines = ["LITERT_COMPILE_LIBRARY"],
    visibility = [
        "//litert:litert_friends",
        "//litert/c:__pkg__",
        "//litert/cc/internal:__pkg__",
    ],
    deps = [
        ":litert_accelerator",
        ":litert_runtime_c_api",
        "//litert/c:litert_common",
        "//litert/c:litert_compiled_model_impl",
        "//litert/c:litert_environment_impl",
        "//litert/c:litert_environment_options_impl",
        "//litert/c:litert_event_impl",
        "//litert/c:litert_layout",
        "//litert/c:litert_metrics_impl",
        "//litert/c:litert_model_impl",
        "//litert/c:litert_opaque_options_impl",
        "//litert/c:litert_options_impl",
        "//litert/c:litert_tensor_buffer_impl",
    ],
    alwayslink = 1,
)

# Header files that should be part of the shared library: litert/c:litert_runtime_c_api_shared_lib.
_HEADER_FILES_FOR_SHARED_LIB = [
    "litert_abi_header.h",
    "litert_accelerator.h",
    "litert_runtime_context.h",
    "litert_custom_tensor_buffer_handlers_def.h",
    "litert_accelerator_def.h",
    "litert_accelerator_registration.h",
    "litert_delegate_wrapper.h",
    "litert_dispatch_delegate.h",
    "litert_external_litert_buffer_context.h",
    "litert_runtime_api_export.h",
    "litert_tensor_buffer_registry.h",
]

exports_files(srcs = _HEADER_FILES_FOR_SHARED_LIB + ["litert_scheduling_info.h"])

filegroup(
    name = "internal_headers",
    srcs = _HEADER_FILES_FOR_SHARED_LIB,
    visibility = [
        "//litert/c:__pkg__",
        "//litert/cc:__pkg__",
    ],
)

cc_library(
    name = "litert_runtime_builtin_header",
    hdrs = ["litert_runtime_builtin.h"],
    visibility = [
        "//litert/c:__pkg__",
        "//litert/cc:__pkg__",
        "//litert/cc/internal:__pkg__",
        "//litert/kotlin/src/tests/google:__pkg__",
    ],
    deps = [
        ":litert_runtime_c_api",
    ],
)

# Do not use this target directly. It should only be used by Environment.
cc_library(
    name = "litert_runtime_builtin_dynamic",
    srcs = ["litert_runtime_builtin.cc"],
    # The visibility is for testing only, otherwise it would be private.
    visibility = [
        "//litert/cc/internal:__pkg__",
    ],
    deps = [
        ":litert_runtime_builtin_header",
        ":litert_runtime_c_api",
        "//litert/c:litert_runtime_c_api_shared_lib",  # buildcleaner: keep
    ],
    alwayslink = True,
)

cc_library(
    name = "litert_runtime_builtin_static",
    srcs = ["litert_runtime_builtin.cc"],
    visibility = friends_of_litert_runtime_builtin_static() + [
        # This extra visibility is for testing only.
        "//litert/cc:__pkg__",
        "//litert/cc/internal:__pkg__",
        "//litert/kotlin:__pkg__",
        "//litert/kotlin/src/tests/google:__pkg__",
    ],
    deps = [
        ":litert_runtime_api_export",
        ":litert_runtime_builtin_header",
        ":litert_runtime_c_api",
    ],
    alwayslink = True,
)

cc_library(
    name = "litert_runtime_builtin_none",
    srcs = ["litert_runtime_builtin.cc"],
    local_defines = ["LITERT_CC_RUNTIME_BUILTIN_NONE"],
    visibility = litert_jni_friends() + [
        "//litert:litert_friends",
        "//litert/cc:__pkg__",
        "//litert/cc/internal:__pkg__",
        "//litert/kotlin:__pkg__",
    ],
    deps = [
        ":litert_logging",
        ":litert_runtime_builtin_header",
        ":litert_runtime_c_api",
        "//litert/cc:litert_expected",
        "//litert/cc/internal:litert_shared_library",
    ],
    alwayslink = True,
)

# TOML subset parser and encoder for opaque options. Shared by the client
# (option setters) and the runtime (option readers).
cc_library(
    name = "litert_toml_parser",
    srcs = ["litert_toml_parser.cc"],
    hdrs = ["litert_toml_parser.h"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_internal_users",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "litert_toml_parser_test",
    srcs = ["litert_toml_parser_test.cc"],
    deps = [
        ":litert_toml_parser",
        "//litert/c:litert_common",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "litert_options_encoder",
    srcs = ["litert_options_encoder.cc"],
    hdrs = ["litert_options_encoder.h"],
    visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_internal_users",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    deps = [
        "//litert/cc:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "litert_options_encoder_test",
    srcs = ["litert_options_encoder_test.cc"],
    deps = [
        ":litert_options_encoder",
        ":litert_toml_parser",
        "//litert/c:litert_common",
        "//litert/cc:litert_common",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# Files that make up the LiteRT C++ SDK.
#
# lint IfChange(litert_cc_sdk_files)
filegroup(
    name = "litert_cc_sdk_files",
    srcs = [
        "litert_accelerator.h",
        "litert_logging.cc",
        "litert_logging.h",
        "litert_options_encoder.cc",
        "litert_options_encoder.h",
        "litert_options_helper.h",
        "litert_runtime_api_export.h",
        "litert_runtime_builtin.cc",
        "litert_runtime_builtin.h",
        "litert_runtime_c_api.h",
        "litert_scheduling_info.h",
        "litert_toml_parser.cc",
        "litert_toml_parser.h",
    ],
    visibility = ["//litert/cc_sdk:__pkg__"],
)
# lint ThenChange(litert/cc_sdk/litert_cc_sdk_hdrs.txt, litert/cc_sdk/litert_cc_sdk_srcs.txt)
