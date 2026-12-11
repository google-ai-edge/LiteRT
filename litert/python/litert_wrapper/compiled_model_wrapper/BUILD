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

# copybara:uncomment load("@rules_python//python:py_test.bzl", "py_test")
load("@org_tensorflow//tensorflow:tensorflow.default.bzl", "pybind_extension")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_python//python:py_library.bzl", "py_library")

# PROTOBUF_USE_DLLS and ABSL_CONSUME_DLL tell protobuf/absl headers to assume DLL linkage and decorate symbols with __declspec(dllimport).
# In our build, the pybind module is not consuming prebuilt protobuf/absl DLLs; it’s linking against the static libs
# If those macros are left on, MSVC treats symbols as imported from a DLL that doesn’t exist, which leads to odr violations.
WINDOWS_PYBIND_UNDEFS = select({
    "//litert:windows": [
        "/UPROTOBUF_USE_DLLS",
        "/UABSL_CONSUME_DLL",
    ],
    "//conditions:default": [],
})

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

cc_library(
    name = "compiled_model_wrapper_lib",
    srcs = ["compiled_model_wrapper.cc"],
    hdrs = [
        "compiled_model_wrapper.h",
    ],
    deps = [
        ":apple_coreai_compilation_options",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer",
        "//litert/c/options:litert_cpu_options",
        "//litert/c/options:litert_intel_openvino_options",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_layout",
        "//litert/cc:litert_model_types",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/internal:litert_extended_model",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/options:litert_gpu_options",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/python/litert_wrapper/common:litert_wrapper_utils",
        "//tflite:framework",
        "//tflite/core:framework",
        "//third_party/py/python_runtime:headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

pybind_extension(
    name = "_pywrap_litert_compiled_model_wrapper",
    srcs = [
        "compiled_model_wrapper_pybind11.cc",
    ],
    hdrs = ["compiled_model_wrapper.h"],
    common_lib_packages = ["litert/python"],
    copts = WINDOWS_PYBIND_UNDEFS,
    link_in_framework = True,
    linkopts = select({
        "//litert:ios": ["-framework Metal"],
        "//litert:macos": ["-framework Metal"],
        "//conditions:default": [],
    }),
    pytype_srcs = [
        "_pywrap_litert_compiled_model_wrapper.pyi",
    ],
    wrap_py_init = True,
    deps = [
        ":compiled_model_wrapper_lib",
        "//litert/cc:litert_compiled_model",
        "//litert/cc/internal:litert_extended_model",
        "//tflite:framework",
        "//third_party/py/python_runtime:headers",
        "@pybind11",
    ],
)

py_library(
    name = "options",
    srcs = [
        "apple_coreai_options.py",
        "cpu_kernel_mode.py",
        "cpu_options.py",
        "gpu_options.py",
        "hardware_accelerator.py",
        "intel_openvino_options.py",
        "option_utils.py",
        "options.py",
        "qualcomm_options.py",
    ],
    # copybara:uncomment strict_deps = False,
    # copybara:uncomment type_checking = False,
    visibility = ["//visibility:public"],
)

py_library(
    name = "compiled_model",
    srcs = [
        "apple_coreai_options.py",
        "compiled_model.py",
        "cpu_kernel_mode.py",
        "cpu_options.py",
        "gpu_options.py",
        "hardware_accelerator.py",
        "intel_openvino_options.py",
        "option_utils.py",
        "options.py",
        "qualcomm_options.py",
    ],
    # copybara:uncomment strict_deps = False,
    # copybara:uncomment type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        ":_pywrap_litert_compiled_model_wrapper",
        "//litert/python/litert_wrapper/environment_wrapper:environment",
        "//litert/python/litert_wrapper/tensor_buffer_wrapper:tensor_buffer",
    ],
)

cc_library(
    name = "apple_coreai_compilation_options",
    srcs = ["apple_coreai_compilation_options.cc"],
    hdrs = ["apple_coreai_compilation_options.h"],
    visibility = ["//visibility:private"],
    deps = [
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_apple_coreai_options",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "apple_coreai_compilation_options_test",
    srcs = ["apple_coreai_compilation_options_test.cc"],
    deps = [
        ":apple_coreai_compilation_options",
        "//litert/c:litert_common",
        "//litert/c:litert_opaque_options",
        "//litert/c:litert_options",
        "//litert/c/options:litert_apple_coreai_options",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_options",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

# copybara:uncomment_begin(google-only)
# py_test(
#     name = "apple_coreai_options_test",
#     srcs = ["apple_coreai_options_test.py"],
#     data = ["//litert/test:testdata/add_simple.tflite"],
#     # copybara:uncomment type_checking = False,
#     deps = [
#         ":_pywrap_litert_compiled_model_wrapper",
#         ":compiled_model",
#         ":options",
#         "//pyglib:resources",
#         "@absl_py//absl/testing:absltest",
#     ],
# )
#
# py_test(
#     name = "compiled_model_unit_test",
#     srcs = ["compiled_model_unit_test.py"],
#     tags = [
#         "no_oss",  # TODO(b/190842754): Enable test in OSS.
#     ],
#     # copybara:uncomment type_checking = False,
#     deps = [
#         ":_pywrap_litert_compiled_model_wrapper",
#         ":compiled_model",
#         "@com_google_protobuf//:protobuf_python:use_fast_cpp_protos",  # Automatically added go/proto_python_upb_flip
#     ],
# )
# copybara:uncomment_end
