# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

load("@org_tensorflow//tensorflow:tensorflow.bzl", "py_test")
load("@org_tensorflow//tensorflow:tensorflow.default.bzl", "pybind_extension")
load("@xla//third_party/rules_python/python:py_binary.bzl", "py_binary")
load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = [
        "//visibility:public",
    ],
    licenses = ["notice"],
)

py_binary(
    name = "modify_model_interface",
    srcs = ["modify_model_interface.py"],
    strict_deps = True,
    # copybara:uncomment type_checking = False,
    deps = [
        ":modify_model_interface_constants",
        ":modify_model_interface_lib",
        "@absl_py//absl:app",
        "@absl_py//absl/flags",
    ],
)

py_library(
    name = "modify_model_interface_lib",
    srcs = ["modify_model_interface_lib.py"],
    strict_deps = True,
    # copybara:uncomment type_checking = False,
    deps = [
        ":_pywrap_modify_model_interface",
        ":modify_model_interface_constants",
        "//tflite/python:schema_py",
    ],
)

# Use --config=disable_tf_lite_py when running this test under github.
py_test(
    name = "modify_model_interface_lib_test",
    srcs = ["modify_model_interface_lib_test.py"],
    strict_deps = True,
    # copybara:uncomment type_checking = False,
    deps = [
        ":modify_model_interface_lib",
        #internal proto upb dep
        "@org_tensorflow//third_party/py/numpy",
        "@org_tensorflow//tensorflow:tensorflow_py",
        "//tflite/python:lite",
        "@org_tensorflow//tensorflow/python/framework:test_lib",
        "@org_tensorflow//tensorflow/python/platform:client_testlib",
    ],
)

py_library(
    name = "modify_model_interface_constants",
    srcs = ["modify_model_interface_constants.py"],
    strict_deps = True,
    # copybara:uncomment type_checking = False,
    deps = ["@org_tensorflow//tensorflow/python/framework:dtypes"],
)

pybind_extension(
    name = "_pywrap_modify_model_interface",
    srcs = ["modify_model_interface.cc"],
    common_lib_packages = [
        "litert/python",
        "tflite/python",
    ],
    enable_stub_generation = True,
    pytype_srcs = [
        "_pywrap_modify_model_interface.pyi",
    ],
    wrap_py_init = True,
    deps = [
        "//tflite/schema:schema_fbs",
        "//tflite/tools/optimize:modify_model_interface",
        "@pybind11",
    ],
)
