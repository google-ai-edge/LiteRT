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

# LiteRT IR passes of the Apple CoreAI compiler. They run between shape
# inference and lowering and make the IR "CoreAI-lowering-ready": explicit
# (de)quantization and fp16 casts (precision pass), NCHW spatial operators
# with explicit transposes (layout pass).

load("@rules_python//python:py_library.bzl", "py_library")
load(
    "//litert/vendors/apple_coreai/build_defs:macos_py.bzl",
    pytype_strict_contrib_test = "coreai_pytype_strict_contrib_test",
)

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:litert_python_internal_users"],
)

# The CoreAI SDK needs a host that can run its compiler; tests are skipped on
# Windows like the rest of the Python AOT tests.
_TEST_TARGET_COMPATIBLE_WITH = select({
    "//litert:windows": ["@platforms//:incompatible"],
    "//conditions:default": [],
})

py_library(
    name = "ir_utils",
    srcs = ["ir_utils.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        "//litert/python/aot/vendors/apple_coreai/core:dtypes",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "ir_utils_test",
    srcs = ["ir_utils_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":ir_utils",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
    ],
)

py_library(
    name = "composites",
    srcs = ["composites.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":ir_utils",
        "//litert/python/aot/vendors/apple_coreai/core:lowering",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/aot/vendors/apple_coreai/core:registry",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "composites_test",
    srcs = ["composites_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":composites",
        ":precision",
        ":test_util",
        "//litert/python/aot/vendors/apple_coreai/core:lowering",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/aot/vendors/apple_coreai/core/testing:tflite_model_builder",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "patterns",
    srcs = ["patterns.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":ir_utils",
        "//litert/python/aot/vendors/apple_coreai/core:dtypes",
        "//litert/python/aot/vendors/apple_coreai/core:fused_activation",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/aot/vendors/apple_coreai/core:registry",
        "//litert/python/litert_model",
        # copybara:uncomment "//third_party/py/flatbuffers",
        "//third_party/py/numpy",
        "//tflite/python:schema_py",
    ],
)

pytype_strict_contrib_test(
    name = "patterns_test",
    srcs = ["patterns_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":defaults",
        ":patterns",
        ":test_util",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/aot/vendors/apple_coreai/core:registry",
        "//litert/python/aot/vendors/apple_coreai/core/ops:composite",
        "//litert/python/aot/vendors/apple_coreai/core/ops:elementwise",
        "//litert/python/aot/vendors/apple_coreai/core/ops:linalg",
        "//litert/python/aot/vendors/apple_coreai/core/ops:quant",
        "//litert/python/aot/vendors/apple_coreai/core/ops:reduce",
        "//litert/python/aot/vendors/apple_coreai/core/ops:shape",
        "//litert/python/aot/vendors/apple_coreai/core/testing:op_test_harness",
        "//litert/python/aot/vendors/apple_coreai/core/testing:tflite_model_builder",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "axis_remap",
    srcs = ["axis_remap.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":ir_utils",
        "//litert/python/aot/vendors/apple_coreai/core:layout",
        "//litert/python/aot/vendors/apple_coreai/core:registry",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "axis_remap_test",
    srcs = ["axis_remap_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":axis_remap",
        ":ir_utils",
        "//litert/python/aot/vendors/apple_coreai/core:registry",
        "//litert/python/aot/vendors/apple_coreai/core/testing:tflite_model_builder",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "precision",
    srcs = ["precision.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":ir_utils",
        "//litert/python/aot/vendors/apple_coreai/core:fused_activation",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/aot/vendors/apple_coreai/core:registry",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "precision_test",
    srcs = ["precision_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":precision",
        ":test_util",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/aot/vendors/apple_coreai/core:registry",
        "//litert/python/aot/vendors/apple_coreai/core/testing:tflite_model_builder",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "layout",
    srcs = ["layout.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":axis_remap",
        ":ir_utils",
        "//litert/python/aot/vendors/apple_coreai/core:layout",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/aot/vendors/apple_coreai/core:registry",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "layout_test",
    srcs = ["layout_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":layout",
        ":test_util",
        "//litert/python/aot/vendors/apple_coreai/core:layout",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/aot/vendors/apple_coreai/core:registry",
        "//litert/python/aot/vendors/apple_coreai/core/testing:tflite_model_builder",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "defaults",
    srcs = ["defaults.py"],
    # copybara:uncomment type_checking = True,
    visibility = [
        "//litert:litert_python_internal_users",
        "//litert/vendors/apple_coreai/tools:__pkg__",
    ],
    deps = [
        ":composites",
        ":layout",
        ":patterns",
        ":precision",
        "//litert/python/aot/vendors/apple_coreai/core:pipeline",
    ],
)

pytype_strict_contrib_test(
    name = "defaults_test",
    srcs = ["defaults_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":composites",
        ":defaults",
        ":layout",
        ":patterns",
        ":precision",
        ":test_util",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/aot/vendors/apple_coreai/core:pipeline",
        "//litert/python/aot/vendors/apple_coreai/core/testing:tflite_model_builder",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
    ],
)

py_library(
    name = "test_util",
    testonly = True,
    srcs = ["test_util.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        "//litert/python/aot/vendors/apple_coreai/core:registry",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "numerics_test",
    srcs = ["numerics_test.py"],
    shard_count = 4,
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":defaults",
        ":layout",
        ":precision",
        ":test_util",
        "//litert/python/aot/vendors/apple_coreai/core:coreai_adapter",
        "//litert/python/aot/vendors/apple_coreai/core:dtypes",
        "//litert/python/aot/vendors/apple_coreai/core:lowering",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/aot/vendors/apple_coreai/core:quantization",
        "//litert/python/aot/vendors/apple_coreai/core:registry",
        "//litert/python/aot/vendors/apple_coreai/core/ops:common",
        "//litert/python/aot/vendors/apple_coreai/core/ops:elementwise",
        "//litert/python/aot/vendors/apple_coreai/core/ops:quant",
        "//litert/python/aot/vendors/apple_coreai/core/ops:reduce",
        "//litert/python/aot/vendors/apple_coreai/core/ops:shape",
        "//litert/python/aot/vendors/apple_coreai/core/testing:op_test_harness",
        "//litert/python/aot/vendors/apple_coreai/core/testing:tflite_model_builder",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)
