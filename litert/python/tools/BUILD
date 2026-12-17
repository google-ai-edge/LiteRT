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
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//visibility:public"],
)

py_library(
    name = "flatbuffer_utils",
    srcs = ["flatbuffer_utils.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":mmap_utils",
        # Dependency placeholder: gfile,
        # copybara:uncomment "//third_party/py/flatbuffers",
        "//third_party/py/numpy",
        "//tflite/python:schema_py",
    ],
)

py_test(
    name = "flatbuffer_utils_test",
    srcs = ["flatbuffer_utils_test.py"],
    tags = ["no_oss"],
    # copybara:uncomment type_checking = False,
    deps = [
        ":flatbuffer_utils",
        "@absl_py//absl/testing:absltest",
        # copybara:uncomment "//third_party/py/flatbuffers",
        "//tflite/python:schema_py",
    ],
)

py_test(
    name = "flatbuffer_utils_overflow_test",
    srcs = ["flatbuffer_utils_overflow_test.py"],
    deps = [
        ":flatbuffer_utils",
    ],
)

py_library(
    name = "mmap_utils",
    srcs = ["mmap_utils.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        # Dependency placeholder: gfile,
    ],
)

py_test(
    name = "mmap_utils_test",
    srcs = ["mmap_utils_test.py"],
    target_compatible_with = select({
        "//litert:windows": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    # copybara:uncomment type_checking = False,
    deps = [
        ":mmap_utils",
        # Dependency placeholder: gfile,
        "@absl_py//absl/testing:absltest",
    ],
)

py_library(
    name = "benchmark_litert_model",
    srcs = ["benchmark_litert_model.py"],
    imports = ["."],
    # copybara:uncomment type_checking = True,
    deps = [
        # Dependency placeholder: gfile,
        "@ml_dtypes_py//ml_dtypes",
        "//third_party/py/numpy",
    ],
)

py_test(
    name = "benchmark_litert_model_test",
    srcs = ["benchmark_litert_model_test.py"],
    # copybara:uncomment type_checking = False,
    deps = [
        ":benchmark_litert_model",
        "//litert/python/litert_wrapper/compiled_model_wrapper:options",
        "//third_party/py/numpy",
        "@ml_dtypes_py//ml_dtypes",
    ],
)
