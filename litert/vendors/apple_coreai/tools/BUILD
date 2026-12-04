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

# LCAI tooling: turns any compiled CoreAI `.aimodel` bundle into an LCAI
# container (`aimodel_to_lcai`) and an LCAI container into a LiteRT model that
# runs on the Apple CoreAI dispatch library (`lcai_to_tflite`). See README.md.

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_python//python:py_library.bzl", "py_library")
load(
    "//litert/vendors/apple_coreai/build_defs:macos_py.bzl",
    "coreai_py_test",
    "coreai_pytype_strict_binary",
    "coreai_pytype_strict_contrib_test",
)

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:litert_internal_users"],
)

# The CoreAI SDK ships Linux and macOS libraries only; the LCAI reader targets
# POSIX hosts.
_POSIX_ONLY = select({
    "//litert:windows": ["@platforms//:incompatible"],
    "//conditions:default": [],
})

# Python: .aimodel -> .lcai

py_library(
    name = "lcai_writer",
    srcs = ["lcai_writer.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema_py",
        # copybara:uncomment "//third_party/py/flatbuffers",
    ],
)

coreai_pytype_strict_contrib_test(
    name = "lcai_writer_test",
    srcs = ["lcai_writer_test.py"],
    target_compatible_with = _POSIX_ONLY,
    deps = [
        ":lcai_writer",
        "@absl_py//absl/testing:absltest",
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema_py",
        "@absl_py//absl/testing:parameterized",
        # copybara:uncomment "//third_party/py/flatbuffers",
    ],
)

py_library(
    name = "aimodel_manifest",
    srcs = ["aimodel_manifest.py"],
    target_compatible_with = _POSIX_ONLY,
    # copybara:uncomment type_checking = True,
    deps = [
        ":lcai_writer",
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema_py",
        "//third_party/py/coreai",
    ],
)

py_library(
    name = "aimodel_test_util",
    testonly = True,
    srcs = ["aimodel_test_util.py"],
    target_compatible_with = _POSIX_ONLY,
    # copybara:uncomment type_checking = True,
    deps = ["//third_party/py/coreai"],
)

coreai_pytype_strict_contrib_test(
    name = "aimodel_manifest_test",
    srcs = ["aimodel_manifest_test.py"],
    data = ["dispatch_element_types.txt"],
    target_compatible_with = _POSIX_ONLY,
    deps = [
        ":aimodel_manifest",
        ":aimodel_test_util",
        ":lcai_writer",
        "//litert/python/aot/core:common",
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema_py",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

coreai_pytype_strict_binary(
    name = "aimodel_to_lcai",
    srcs = ["aimodel_to_lcai.py"],
    target_compatible_with = _POSIX_ONLY,
    deps = [
        ":aimodel_manifest",
        ":lcai_writer",
        "@absl_py//absl:app",
        "@absl_py//absl/flags",
    ],
)

py_library(
    name = "aimodel_device_compiler",
    srcs = ["aimodel_device_compiler.py"],
    # copybara:uncomment # copybara:uncomment type_checking = True,
)

py_library(
    name = "fake_coreai_build",
    testonly = True,
    srcs = ["fake_coreai_build.py"],
    # copybara:uncomment # copybara:uncomment type_checking = True,
    visibility = ["//litert:litert_python_internal_users"],
    deps = [":aimodel_device_compiler"],
)

coreai_py_test(
    name = "aimodel_device_compiler_test",
    srcs = ["aimodel_device_compiler_test.py"],
    target_compatible_with = _POSIX_ONLY,
    # copybara:uncomment # copybara:uncomment type_checking = True,
    deps = [
        ":aimodel_device_compiler",
        ":fake_coreai_build",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

# C++: .lcai -> .tflite

cc_library(
    name = "lcai_dispatch_model",
    srcs = ["lcai_dispatch_model.cc"],
    hdrs = ["lcai_dispatch_model.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/core:build_stamp",
        "//litert/core/model",
        "//litert/core/model:model_serialize",
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema",
        "//litert/vendors/apple_coreai/utils:lcai_extraction_util",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_binary(
    name = "lcai_to_tflite",
    srcs = ["lcai_to_tflite.cc"],
    deps = [
        ":lcai_dispatch_model",
        "//litert/c:litert_common",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/flags:usage",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "lcai_test_util",
    testonly = True,
    srcs = ["lcai_test_util.cc"],
    hdrs = ["lcai_test_util.h"],
    deps = [
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema",
        "//litert/vendors/apple_coreai/utils:lcai_extraction_util",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_test(
    name = "lcai_dispatch_model_test",
    srcs = ["lcai_dispatch_model_test.cc"],
    deps = [
        ":lcai_dispatch_model",
        ":lcai_test_util",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/core:build_stamp",
        "//litert/core:dispatch_op_schema",
        "//litert/core/model",
        "//litert/core/model:model_load",
        "//litert/test:matchers",
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema",
        "//litert/vendors/apple_coreai/utils:lcai_extraction_util",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# Runs built dispatch models through LiteRtCompiledModel and the statically
# linked Apple CoreAI dispatch API on the fake CoreAI runtime.
cc_test(
    name = "lcai_dispatch_model_e2e_test",
    srcs = ["lcai_dispatch_model_e2e_test.cc"],
    data = ["dispatch_element_types.txt"],
    deps = [
        ":lcai_dispatch_model",
        ":lcai_test_util",
        "//litert/c:litert_common",
        "//litert/c:litert_compiled_model",
        "//litert/c:litert_model",
        "//litert/c:litert_model_types",
        "//litert/c:litert_opaque_options",
        "//litert/c:litert_options",
        "//litert/c:litert_tensor_buffer",
        "//litert/c:litert_tensor_buffer_requirements",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_layout",
        "//litert/cc/options:litert_apple_coreai_options",
        "//litert/runtime/dispatch",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/vendors/apple_coreai/dispatch:dispatch_api_cc",
        "//litert/vendors/apple_coreai/dispatch:dispatch_api_static_cc",
        "//litert/vendors/apple_coreai/dispatch/testing:fake_coreai_runtime",
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema",
        "//litert/vendors/apple_coreai/utils:lcai_extraction_util",
        "@com_google_absl//absl/synchronization",
        "@com_google_googletest//:gtest_main",
    ],
)

# End to end: SDK-compiled .aimodel -> aimodel_to_lcai -> lcai_to_tflite.
coreai_pytype_strict_contrib_test(
    name = "aimodel_to_tflite_test",
    srcs = ["aimodel_to_tflite_test.py"],
    data = [
        ":aimodel_to_lcai",
        ":lcai_to_tflite",
    ],
    target_compatible_with = _POSIX_ONLY,
    deps = [
        ":aimodel_manifest",
        ":aimodel_test_util",
        ":lcai_writer",
        "@absl_py//absl/testing:absltest",
        "//litert/python/aot/core:common",
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema_py",
        # copybara:uncomment "//third_party/py/flatbuffers",
        "//tflite/python:schema_py",
    ],
)
