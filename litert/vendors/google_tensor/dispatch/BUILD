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
# copybara:uncomment load("INTERNAL_ACCEL_RUNTIME/common:build_defs.bzl", "compile_model")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

# copybara:uncomment load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("//litert/build_common:litert_build_defs.bzl", "litert_dispatch_api")
load("//litert/build_common:special_rule.bzl", "litert_android_linkopts")
# copybara:uncomment load("//litert/integration_test:litert_device.bzl", "litert_device_test")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:litert_internal_users"],
)

# copybara:uncomment_begin(google-only)
# genrule(
#     name = "sb_api_h",
#     srcs = ["//third_party/odml/infra/southbound:sb_api.h"],
#     outs = ["sb_api.h"],
#     cmd = "cp $< $@",
# )
#
# genrule(
#     name = "sb_api_late_binding_cc",
#     srcs = ["INTERNAL_ACCEL_RUNTIME/star_ship/south_bound:sb_api_late_binding.cc"],
#     outs = ["sb_api_late_binding.cc"],
#     # Replace g3 header path with that of the copy made above.
#     cmd = "sed 's|third_party/odml/infra/southbound/sb_api.h|third_party/odml/litert/litert/vendors/google_tensor/dispatch/sb_api.h|g' $< > $@",
# )
#
# genrule(
#     name = "sb_api_features_h",
#     srcs = ["INTERNAL_ACCEL_RUNTIME/star_ship/south_bound:sb_api_features.h"],
#     outs = ["sb_api_features.h"],
#     # Replace g3 header path with that of the copy made above.
#     cmd = "sed 's|third_party/odml/infra/southbound/sb_api.h|third_party/odml/litert/litert/vendors/google_tensor/dispatch/sb_api.h|g' $< > $@",
# )
# copybara:uncomment_end

cc_library(
    name = "dispatch_api_headers",
    hdrs = [
        "dispatch_api.h",
        "dispatch_api_config.h",
        "dispatch_api_macros.h",
        "dispatch_api_utils.h",
        "google_tensor_buffer.h",
        "litert_dispatch_device_context.h",
        "litert_dispatch_graph.h",
        "litert_dispatch_invocation_context.h",
        "litert_dispatch_metrics.h",
        "sb_api.h",
        "sb_api_features.h",
    ],
    defines = select({
        "//litert:build_for_3p": [],
        "//conditions:default": [
            # copybara:uncomment "LITERT_HAS_GOOGLE_TENSOR_PRIVILEGED_OPTIONS_SUPPORT=1",
        ],
    }),
    deps = [
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_metrics_header",
        "//litert/c:litert_profiler_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/c/options:litert_google_tensor_options_type",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc/internal:litert_dispatch_delegate_vendor_options",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:optional_ref",
        "@com_google_absl//absl/types:span",
    ] + select({
        "//litert:build_for_3p": [],
        "//conditions:default": [
            # copybara:uncomment "//litert/c/options/google:litert_google_tensor_privileged_options_type",
        ],
    }),
)

litert_dispatch_api(
    name = "dispatch_api",
    srcs = [
        "dispatch_api.cc",
        "dispatch_api_config.cc",
        "dispatch_api_utils.cc",
        "google_tensor_buffer.cc",
        "litert_dispatch_device_context.cc",
        "litert_dispatch_graph.cc",
        "litert_dispatch_invocation_context.cc",
        "sb_api_late_binding.cc",
    ],
    hdrs = [
        "dispatch_api.h",
        "dispatch_api_config.h",
        "dispatch_api_macros.h",
        "dispatch_api_utils.h",
        "google_tensor_buffer.h",
        "litert_dispatch_device_context.h",
        "litert_dispatch_graph.h",
        "litert_dispatch_invocation_context.h",
        "litert_dispatch_metrics.h",
        "sb_api.h",
        "sb_api_features.h",
    ],
    copts = [
        "-Os",
        "-fno-exceptions",
        "-fno-unwind-tables",
        "-fno-asynchronous-unwind-tables",
        "-ffunction-sections",
        "-fdata-sections",
    ],
    defines = select({
        "//litert:build_for_3p": [],
        "//conditions:default": [
            # copybara:uncomment "LITERT_HAS_GOOGLE_TENSOR_PRIVILEGED_OPTIONS_SUPPORT=1",
        ],
    }),
    export_litert_only = True,
    linkopts = litert_android_linkopts() + [
        "-Wl,-soname=libLiteRtDispatch_GoogleTensor.so",
    ],
    shared_lib_name = "dispatch_api_so",
    so_name = "libLiteRtDispatch_GoogleTensor.so",
    static_srcs = [
        "dispatch_api_static.cc",
    ],
    tags = [
        # Don't build/test in OSS until Southbound is available.
        "nobuilder",
    ],
    visibility = [
        "//litert:litert_public",
        "//platforms/darwinn/tests/sdk_3p/litert_tools:__subpackages__",
    ],
    deps = [
        ":google_tensor_hook",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_header",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_event_header",
        "//litert/c:litert_event_type",
        "//litert/c:litert_metrics_header",
        "//litert/c:litert_model_types",
        "//litert/c:litert_profiler_types",
        "//litert/c:litert_tensor_buffer_header",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper",
        "//litert/c/internal:litert_logging_helper_with_runtime_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/c/options:litert_google_tensor_options",
        "//litert/c/options:litert_google_tensor_options_type",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/cc/internal:litert_dispatch_delegate_vendor_options",
        "//litert/runtime:dmabuf_buffer",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:optional_ref",
        "@com_google_absl//absl/types:span",
    ] + select({
        "//litert:build_for_3p": [],
        "//conditions:default": [
            # copybara:uncomment "//litert/c/options/google:litert_google_tensor_privileged_options_type",
            # copybara:uncomment "//litert/vendors/google_tensor/dispatch/google:google_tensor_privileged_options_utils",
        ],
    }),
)

cc_library(
    name = "google_tensor_hook",
    srcs = [
        "google_tensor_hook.cc",
    ],
    hdrs = [
        "google_tensor_hook.h",
    ],
    defines = select({
        "//litert:build_for_3p": [],
        "//conditions:default": [
            # copybara:uncomment "LITERT_GOOGLE_TENSOR_HAS_HOOKS=1",
        ],
    }),
    deps = [
        ":dispatch_api_headers",
        "//litert/c:litert_common",
        "//litert/c:litert_profiler_types",
        "//litert/vendors/c:litert_dispatch_c_api",
    ] + select({
        "//litert:build_for_3p": [],
        "//conditions:default": [
            # copybara:uncomment "//litert/vendors/google_tensor/hooks",
        ],
    }),
)

cc_library(
    name = "dispatch_api_test_fixtures",
    testonly = True,
    srcs = ["dispatch_api_test_fixtures.cc"],
    hdrs = ["dispatch_api_test_fixtures.h"],
    deps = [
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment",
        "//litert/c:litert_environment_options",
        "//litert/c:litert_options",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_context_testonly",
        "//litert/cc:litert_buffer_ref",
        "//litert/core:filesystem_testonly",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_model_npu",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//testing/base/public:gunit_for_library_testonly",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/strings:string_view",
    ],
)

# copybara:uncomment_begin(google-only)
# compile_model(
#     name = "simple_model_reference_bin",
#     chip_family = INTERNAL_ACCEL_CHIP_FAMILY_24,
#     chip_variant = INTERNAL_ACCEL_CHIP_VARIANT_0,
#     compiled_binary_file = "simple_model_reference_google_tensor.bin",
#     model_source = "//litert/test:testdata/simple_model.mlir",
# )
#
# cc_test(
#     name = "dispatch_api_simple_model_test_x86",
#     srcs = ["dispatch_api_simple_model_test.cc"],
#     data = [
#         "simple_model_reference_google_tensor.bin",
#         ":dispatch_api_so",
#         "//third_party/darwinn/litert/dispatch:libedgetpu_litert.so",
#     ],
#     deps = [
#         ":dispatch_api_test_fixtures",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/cleanup",
#         "@com_google_absl//absl/strings:str_format",
#         "@com_google_absl//absl/time",
#         "@com_google_absl//absl/types:span",
#         "//third_party/darwinn/driver_shared/fence:fence_test_util",
#         "//litert/c:litert_common",
#         "//litert/c:litert_event_type",
#         "//litert/c:litert_runtime_c_api_shared_lib",
#         "//litert/c/internal:litert_logging",
#         "//litert/c/internal:litert_runtime_context_testonly",
#         "//litert/c/options/google:litert_google_tensor_privileged_options",
#         "//litert/test:matchers",
#         "//litert/test:simple_model_npu",
#         "//litert/vendors/c:litert_dispatch_c_api",
#         "INTERNAL_THREAD_PKG",
#     ],
# )
#
# litert_device_test(
#     name = "dispatch_api_simple_model_test",
#     srcs = ["dispatch_api_simple_model_test.cc"],
#     backend_id = "google_tensor",
#     data = [
#         "//litert/test:testdata/simple_model_google_tensor.bin",
#     ],
#     tags = [
#         "nobuilder",
#         "notap",
#     ],
#     deps = [
#         ":dispatch_api_test_fixtures",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/cleanup",
#         "@com_google_absl//absl/strings:str_format",
#         "@com_google_absl//absl/time",
#         "@com_google_absl//absl/types:span",
#         "//third_party/darwinn/driver_shared/fence:fence_test_util",
#         "//litert/c:litert_common",
#         "//litert/c:litert_event_type",
#         "//litert/c:litert_runtime_c_api_shared_lib",
#         "//litert/c/internal:litert_logging",
#         "//litert/c/internal:litert_runtime_context_testonly",
#         "//litert/c/options/google:litert_google_tensor_privileged_options",
#         "//litert/test:matchers",
#         "//litert/test:simple_model_npu",
#         "//litert/vendors/c:litert_dispatch_c_api",
#         "INTERNAL_THREAD_PKG",
#     ],
# )
#
# cc_test(
#     name = "dispatch_api_static_test",
#     srcs = ["dispatch_api_static_test.cc"],
#     data = [
#         "simple_model_reference_google_tensor.bin",
#         "//third_party/darwinn/litert/dispatch:libedgetpu_litert.so",
#         "//litert/test:testdata/simple_model_npu.tflite",
#     ],
#     deps = [
#         ":dispatch_api_headers",
#         ":dispatch_api_static",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/types:span",
#         "//litert/c:litert_common",
#         "//litert/c:litert_compiled_model",
#         "//litert/c:litert_environment",
#         "//litert/c:litert_environment_options",
#         "//litert/c:litert_model",
#         "//litert/c:litert_model_types",
#         "//litert/c:litert_options",
#         "//litert/c:litert_tensor_buffer",
#         "//litert/c:litert_tensor_buffer_types",
#         "//litert/cc:litert_buffer_ref",
#         "//litert/cc:litert_common",
#         "//litert/cc:litert_compiled_model",
#         "//litert/cc:litert_environment",
#         "//litert/cc:litert_event",
#         "//litert/cc:litert_expected",
#         "//litert/cc:litert_macros",
#         "//litert/cc:litert_options",
#         "//litert/cc:litert_tensor_buffer",
#         "//litert/cc:litert_tensor_buffer_types",
#         "//litert/cc/options:litert_google_tensor_options",
#         "//litert/core/model:model_buffer",
#         "//litert/test:common",
#         "//litert/test:matchers",
#         "//litert/test:simple_model_npu",
#     ],
# )
#
# cc_test(
#     name = "google_tensor_buffer_test",
#     srcs = ["google_tensor_buffer_test.cc"],
#     deps = [
#         ":dispatch_api_headers",
#         ":dispatch_api_static",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/cleanup",
#         "@com_google_absl//absl/strings",
#         "//litert/c:litert_common",
#         "//litert/c:litert_custom_tensor_buffer",
#         "//litert/c:litert_environment",
#         "//litert/c:litert_environment_options",
#         "//litert/c:litert_model_types",
#         "//litert/c:litert_tensor_buffer_types",
#         "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
#         "//litert/cc:litert_expected",
#         "//litert/cc:litert_layout",
#         "//litert/test:matchers",
#         "//litert/vendors/c:litert_dispatch_c_api",
#     ],
# )
#
# cc_test(
#     name = "dispatch_api_utils_test",
#     srcs = ["dispatch_api_utils_test.cc"],
#     data = [
#         "simple_model_reference_google_tensor.bin",
#         ":dispatch_api_so",
#         "//third_party/darwinn/litert/dispatch:libedgetpu_litert.so",
#     ],
#     deps = [
#         ":dispatch_api_headers",
#         ":dispatch_api_static",
#         ":dispatch_api_test_fixtures",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/strings:string_view",
#         "@com_google_absl//absl/types:optional_ref",
#         "@com_google_absl//absl/types:span",
#         "//litert/c:litert_common",
#         "//litert/c/internal:litert_runtime_context_testonly",
#         "//litert/cc:litert_environment",
#         "//litert/cc:litert_expected",
#         "//litert/cc:litert_macros",
#         "//litert/cc:litert_opaque_options",
#         "//litert/cc:litert_options",
#         "//litert/cc/internal:litert_dispatch_delegate_vendor_options",
#         "//litert/cc/internal:litert_handle",
#         "//litert/cc/options:litert_google_tensor_options",
#         "//litert/test:matchers",
#         "//litert/vendors/c:litert_dispatch_c_api",
#     ],
# )
#
# copybara:uncomment_end

sh_test(
    name = "google_tensor_dispatch_so_symbol_test",
    srcs = ["//litert/test:litert_c_api_dependency_test.sh"],
    args = [
        "LiteRtDispatchQueryInterface",
        "$(rootpath :dispatch_api_so)",
    ],
    data = [
        ":dispatch_api_so",
    ],
)
