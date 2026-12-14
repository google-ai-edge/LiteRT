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

load("@bazel_skylib//rules:copy_file.bzl", "copy_file")
load("@build_bazel_rules_apple//apple:ios.bzl", "ios_framework")
load("@build_bazel_rules_apple//apple:macos.bzl", "macos_dylib")
load("@build_bazel_rules_swift//swift:swift.bzl", "swift_library", "swift_test")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//litert:litert_internal_users"],
)

# Platform-independent C++ dispatch layer. Compiles and passes unit tests on
# both Linux and macOS against the C ABI in `coreai_runtime_wrapper.h`. The
# library does not define that ABI: binaries must also link exactly one of
# `:coreai_runtime_wrapper_swift` (through `:dispatch_api_AppleCoreAI`) or the
# test fake `//litert/vendors/apple_coreai/dispatch/testing:fake_coreai_runtime`,
# otherwise the `CoreAi*` symbols are unresolved at link time.
cc_library(
    name = "dispatch_api_cc",
    srcs = [
        "coreai_tensor_buffer.cc",
        "dispatch_api.cc",
        "litert_dispatch_device_context.cc",
        "litert_dispatch_invocation_context.cc",
    ],
    hdrs = [
        "coreai_runtime_wrapper.h",
        "coreai_tensor_buffer.h",
        "litert_dispatch_device_context.h",
        "litert_dispatch_invocation_context.h",
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_header",
        "//litert/c:litert_tensor_buffer_requirements_header",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_runtime_context",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_scheduling_info",
        "//litert/c/options:litert_apple_coreai_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_context_wrapper",
        "//litert/cc/internal:litert_opaque_options_wrapper",
        "//litert/cc/internal:litert_options_wrapper",
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema",
        "//litert/vendors/apple_coreai/utils:lcai_extraction_util",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
    ],
    alwayslink = True,
)

cc_library(
    name = "dispatch_api_static_cc",
    srcs = ["dispatch_api_static.cc"],
    deps = [
        ":dispatch_api_cc",
        "//litert/vendors/c:litert_dispatch_c_api",
    ],
    alwayslink = True,
)

_APPLE_ONLY = [
    "@build_bazel_apple_support//constraints:device",
] + select({
    "@platforms//os:ios": [],
    "@platforms//os:macos": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

swift_library(
    name = "coreai_runtime_wrapper_swift",
    srcs = ["coreai_runtime_wrapper.swift"],
    module_name = "CoreAiRuntimeWrapper",
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    target_compatible_with = _APPLE_ONLY,
    visibility = ["//visibility:private"],
    deps = [
        # Dependency placeholder: apple_frameworks CoreAI,
        # Dependency placeholder: apple_frameworks Darwin,
        # Dependency placeholder: apple_frameworks Foundation,
        # Dependency placeholder: apple_frameworks IOSurface,
    ],
)

cc_library(
    name = "dispatch_api_AppleCoreAI",
    linkopts = [
        "-weak_framework CoreAI",
        "-framework Foundation",
        "-framework IOSurface",
    ],
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    target_compatible_with = _APPLE_ONLY,
    deps = [
        ":coreai_runtime_wrapper_swift",
        ":dispatch_api_cc",
    ],
    alwayslink = True,
)

cc_library(
    name = "dispatch_api_AppleCoreAI_static",
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    target_compatible_with = _APPLE_ONLY,
    deps = [
        ":dispatch_api_AppleCoreAI",
        ":dispatch_api_static_cc",
    ],
    alwayslink = True,
)

# The macOS dispatch library, shipped in `litert_prebuilts.zip` (macos_arm64) and
# the `ai-edge-litert-sdk-apple-coreai` pip package. It exports only
# `LiteRtDispatchQueryInterface`.
macos_dylib(
    name = "build_libLiteRtDispatch_AppleCoreAI_dylib",
    exported_symbols_lists = [
        "//litert/build_common:export_litert_only_darwin.lds",
    ],
    linkopts = [
        "-install_name @rpath/libLiteRtDispatch_AppleCoreAI.dylib",
        "-headerpad_max_install_names",
    ],
    minimum_os_version = "27.0",
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":dispatch_api_AppleCoreAI",
    ],
)

copy_file(
    name = "libLiteRtDispatch_AppleCoreAI_dylib",
    src = ":build_libLiteRtDispatch_AppleCoreAI_dylib",
    out = "libLiteRtDispatch_AppleCoreAI.dylib",
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    target_compatible_with = ["@platforms//os:macos"],
)

# The iOS dispatch library, shipped in `litert_prebuilts.zip` (ios_arm64). iOS
# devices only: the simulator SDK has no CoreAI framework.
ios_framework(
    name = "build_libLiteRtDispatch_AppleCoreAI_framework",
    bundle_id = "com.google.litert.dispatch.apple_coreai",
    bundle_name = "libLiteRtDispatch_AppleCoreAI.dylib",
    exported_symbols_lists = [
        "//litert/build_common:export_litert_only_darwin.lds",
    ],
    families = [
        "iphone",
        "ipad",
    ],
    # copybara:uncomment google_create_srl_bindings_module = False,
    infoplists = ["AppleCoreAiDispatchInfo.plist"],
    linkopts = [
        "-install_name @rpath/libLiteRtDispatch_AppleCoreAI.dylib",
        "-headerpad_max_install_names",
    ],
    minimum_os_version = "27.0",
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [":dispatch_api_AppleCoreAI"],
)

cc_test(
    name = "dispatch_api_apple_coreai_test",
    srcs = ["dispatch_api_apple_coreai_test.cc"],
    data = [
        "//litert/test:testdata/simple_model_npu.tflite",
    ],
    deps = [
        ":dispatch_api_cc",
        ":dispatch_api_static_cc",
        "//litert/c:litert_common",
        "//litert/c:litert_compiled_model",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_layout",
        "//litert/c:litert_model",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c:litert_opaque_options",
        "//litert/c:litert_options",
        "//litert/c:litert_tensor_buffer",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_runtime_context",
        "//litert/c/options:litert_apple_coreai_options",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_layout",
        "//litert/cc/options:litert_apple_coreai_options",
        "//litert/core/model",
        "//litert/core/model:model_load",
        "//litert/core/model:model_serialize",
        "//litert/runtime/dispatch",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/vendors/apple_coreai/dispatch/testing:fake_coreai_runtime",
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema",
        "//litert/vendors/apple_coreai/utils:lcai_extraction_util",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

cc_test(
    name = "coreai_runtime_wrapper_darwin_test",
    srcs = ["coreai_runtime_wrapper_darwin_test.cc"],
    linkopts = ["-lobjc"],
    # `manual` skips wildcard expansion (`...` / `:all`) on Macs with Xcode < 27
    # where `CoreAI.framework` is absent from the SDK (matching the other
    # `CoreAI`-dependent targets above). `nobuilder` and `notap` skip Tricorder
    # and TAP Linux runs that pass explicit target labels (bypassing
    # `target_compatible_with`).
    tags = [
        "manual",
        "nobuilder",
        "notap",
        "requires-mac-inputs:hard",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":dispatch_api_AppleCoreAI",
        ":dispatch_api_cc",
        "@com_google_absl//absl/cleanup",
        "@com_google_googletest//:gtest_main",
    ],
)

swift_test(
    name = "coreai_runtime_wrapper_test",
    srcs = ["coreai_runtime_wrapper_test.swift"],
    tags = [
        "manual",
        "nobuilder",
        "notap",
        "requires-mac-inputs:hard",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":coreai_runtime_wrapper_swift",
        # Dependency placeholder: apple_frameworks Foundation,
        # Dependency placeholder: apple_frameworks XCTest,
    ],
)
