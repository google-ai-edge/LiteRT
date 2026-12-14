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
load("@rules_python//python:py_library.bzl", "py_library")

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
    name = "tensor_buffer_wrapper_lib",
    srcs = ["tensor_buffer_wrapper.cc"],
    hdrs = [
        "tensor_buffer_wrapper.h",
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer",
        "//litert/cc:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_model",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/internal:litert_handle",
        "//litert/python/litert_wrapper/common:litert_wrapper_utils",
        "//tflite:framework",
        "//tflite/core:framework",
        "//tflite/types:half",
        "//third_party/py/python_runtime:headers",  # buildcleaner: keep
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/types:span",
    ],
)

pybind_extension(
    name = "_pywrap_litert_tensor_buffer_wrapper",
    srcs = [
        "tensor_buffer_wrapper_pybind11.cc",
    ],
    hdrs = ["tensor_buffer_wrapper.h"],
    common_lib_packages = ["litert/python"],
    copts = WINDOWS_PYBIND_UNDEFS,
    link_in_framework = True,
    linkopts = select({
        "//litert:ios": ["-framework Metal"],
        "//litert:macos": ["-framework Metal"],
        "//conditions:default": [],
    }),
    pytype_srcs = [
        "_pywrap_litert_tensor_buffer_wrapper.pyi",
    ],
    wrap_py_init = True,
    deps = [
        ":tensor_buffer_wrapper_lib",
        "//litert/cc:litert_model",
        "//litert/cc:litert_tensor_buffer",
        "//tflite:framework",
        "//third_party/py/python_runtime:headers",
        "@pybind11",
    ],
)

py_library(
    name = "tensor_buffer",
    srcs = [
        "tensor_buffer.py",
    ],
    # copybara:uncomment strict_deps = False,
    # copybara:uncomment type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        ":_pywrap_litert_tensor_buffer_wrapper",
        "//third_party/py/numpy",
        "@ml_dtypes_py//ml_dtypes",
    ],
)

# copybara:uncomment_begin(google-only)
# py_test(
#     name = "tensor_buffer_test",
#     srcs = ["tensor_buffer_test.py"],
#     # Static linking is required because this loads a cc_binary as a shared
#     # library, which would otherwise create ODR violations.
#     # copybara:uncomment linking_mode = "static",
#     # copybara:uncomment type_checking = False,
#     deps = [
#         ":tensor_buffer",
#         "@ml_dtypes_py//ml_dtypes",
#         "//third_party/py/numpy",
#     ],
# )
# copybara:uncomment_end
