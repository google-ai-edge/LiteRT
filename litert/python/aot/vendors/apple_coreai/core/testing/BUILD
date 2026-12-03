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

# Test-only support for the Apple CoreAI ahead-of-time compiler: an in-memory
# `.tflite` model builder and a compile-and-run harness that lowers models
# through the LiteRT IR and executes them on the CoreAI host runtime. Operator
# tests and later integration tests build on these; nothing here ships in
# production binaries.

load("@rules_python//python:py_library.bzl", "py_library")
load(
    "//litert/vendors/apple_coreai/build_defs:macos_py.bzl",
    pytype_strict_contrib_test = "coreai_pytype_strict_contrib_test",
)

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_testonly = True,
    default_visibility = ["//litert:litert_python_internal_users"],
)

# The CoreAI SDK needs a host that can run its compiler; tests are skipped on
# Windows like the rest of the Python AOT tests.
_TEST_TARGET_COMPATIBLE_WITH = select({
    "//litert:windows": ["@platforms//:incompatible"],
    "//conditions:default": [],
})

py_library(
    name = "tflite_model_builder",
    srcs = ["tflite_model_builder.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        "//litert/python/aot/vendors/apple_coreai/core:dtypes",
        "//litert/python/litert_model",
        # copybara:uncomment "//third_party/py/flatbuffers",
        "//third_party/py/numpy",
        "//tflite/python:schema_py",
    ],
)

pytype_strict_contrib_test(
    name = "tflite_model_builder_test",
    srcs = ["tflite_model_builder_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":tflite_model_builder",
        "//litert/python/aot/vendors/apple_coreai/core:dtypes",
        "//litert/python/aot/vendors/apple_coreai/core:quantization",
        "//litert/python/aot/vendors/apple_coreai/core:registry",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "op_test_harness",
    srcs = ["op_test_harness.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        "//litert/python/aot/vendors/apple_coreai/core:compiler",
        "//litert/python/aot/vendors/apple_coreai/core:composites",
        "//litert/python/aot/vendors/apple_coreai/core:coreai_adapter",
        "//litert/python/aot/vendors/apple_coreai/core:dtypes",
        "//litert/python/aot/vendors/apple_coreai/core:lowering",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/aot/vendors/apple_coreai/core:pipeline",
        "//litert/python/aot/vendors/apple_coreai/core:registry",
        "//litert/python/litert_model",
        "//litert/vendors/apple_coreai/tools:lcai_writer",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
    ],
)

pytype_strict_contrib_test(
    name = "op_test_harness_test",
    srcs = ["op_test_harness_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":op_test_harness",
        ":tflite_model_builder",
        "//litert/python/aot/vendors/apple_coreai/core:coreai_adapter",
        "//litert/python/aot/vendors/apple_coreai/core:lowering",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/aot/vendors/apple_coreai/core:registry",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)
