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

# TFLite operator translators of the Apple CoreAI ahead-of-time compiler, one
# module per operator family. Each module exports `REGISTRATIONS`, a mapping
# from TFLite operator name to `registry.OpRegistration`. Translators lower
# "CoreAI-lowering-ready" LiteRT IR 1:1 (see `core/lowering.py`).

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

_CORE = "//litert/python/aot/vendors/apple_coreai/core"

_TESTING = "//litert/python/aot/vendors/apple_coreai/core/testing"

_TEST_DEPS = [
    _CORE + ":options",
    _CORE + ":registry",
    _TESTING + ":op_test_harness",
    _TESTING + ":tflite_model_builder",
    "@absl_py//absl/testing:absltest",
    "//litert/python/litert_model",
    "@absl_py//absl/testing:parameterized",
    "//third_party/py/numpy",
    "//tflite/python:schema_py",
]

py_library(
    name = "common",
    srcs = ["common.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        _CORE + ":coreai_adapter",
        _CORE + ":dtypes",
        _CORE + ":fused_activation",
        _CORE + ":lowering",
        _CORE + ":registry",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "common_test",
    srcs = ["common_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = _TEST_DEPS + [
        ":common",
        _CORE + ":composites",
        _CORE + ":coreai_adapter",
        _CORE + ":lowering",
    ],
)

py_library(
    name = "elementwise",
    srcs = ["elementwise.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":common",
        _CORE + ":coreai_adapter",
        _CORE + ":dtypes",
        _CORE + ":registry",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "elementwise_test",
    srcs = ["elementwise_test.py"],
    shard_count = 8,
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = _TEST_DEPS + [
        ":common",
        ":elementwise",
        ":quant",
        ":shape",
        _CORE + ":composites",
        _CORE + ":lowering",
    ],
)

py_library(
    name = "shape",
    srcs = ["shape.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":common",
        _CORE + ":coreai_adapter",
        _CORE + ":dtypes",
        _CORE + ":lowering",
        _CORE + ":options",
        _CORE + ":quantization",
        _CORE + ":registry",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "shape_test",
    srcs = ["shape_test.py"],
    shard_count = 8,
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = _TEST_DEPS + [
        ":common",
        ":elementwise",
        ":quant",
        ":shape",
        _CORE + ":coreai_adapter",
        _CORE + ":lowering",
    ],
)

py_library(
    name = "reduce",
    srcs = ["reduce.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":common",
        _CORE + ":coreai_adapter",
        _CORE + ":registry",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "reduce_test",
    srcs = ["reduce_test.py"],
    shard_count = 4,
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = _TEST_DEPS + [
        ":common",
        ":quant",
        ":reduce",
        _CORE + ":coreai_adapter",
    ],
)

py_library(
    name = "quant",
    srcs = ["quant.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":common",
        _CORE + ":coreai_adapter",
        _CORE + ":dtypes",
        _CORE + ":quantization",
        _CORE + ":registry",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "quant_test",
    srcs = ["quant_test.py"],
    shard_count = 4,
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = _TEST_DEPS + [
        ":common",
        ":elementwise",
        ":quant",
        ":shape",
    ],
)

py_library(
    name = "spatial",
    srcs = ["spatial.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":common",
        _CORE + ":coreai_adapter",
        _CORE + ":dtypes",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
    ],
)

py_library(
    name = "linalg",
    srcs = ["linalg.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":common",
        _CORE + ":coreai_adapter",
        _CORE + ":registry",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "linalg_test",
    srcs = ["linalg_test.py"],
    shard_count = 8,
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = _TEST_DEPS + [
        ":common",
        ":linalg",
        ":test_util",
        _CORE + ":lowering",
    ],
)

py_library(
    name = "conv",
    srcs = ["conv.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":common",
        ":spatial",
        _CORE + ":coreai_adapter",
        _CORE + ":dtypes",
        _CORE + ":quantization",
        _CORE + ":registry",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "conv_test",
    srcs = ["conv_test.py"],
    shard_count = 8,
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = _TEST_DEPS + [
        ":common",
        ":conv",
        ":test_util",
    ],
)

py_library(
    name = "pool_resize",
    srcs = ["pool_resize.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":common",
        ":spatial",
        _CORE + ":coreai_adapter",
        _CORE + ":dtypes",
        _CORE + ":registry",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "pool_resize_test",
    srcs = ["pool_resize_test.py"],
    shard_count = 8,
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = _TEST_DEPS + [
        ":common",
        ":pool_resize",
        ":test_util",
        _CORE + ":composites",
        _CORE + ":lowering",
    ],
)

py_library(
    name = "test_util",
    testonly = True,
    srcs = ["test_util.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":all_ops",
        _CORE + "/transforms:defaults",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
    ],
)

py_library(
    name = "space_depth",
    srcs = ["space_depth.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":common",
        ":spatial",
        _CORE + ":coreai_adapter",
        _CORE + ":registry",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "space_depth_test",
    srcs = ["space_depth_test.py"],
    shard_count = 4,
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = _TEST_DEPS + [
        ":space_depth",
        ":test_util",
        _CORE + ":composites",
    ],
)

py_library(
    name = "composite",
    srcs = ["composite.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":common",
        _CORE + ":coreai_adapter",
        _CORE + ":registry",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "composite_test",
    srcs = ["composite_test.py"],
    shard_count = 4,
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = _TEST_DEPS + [
        ":all_ops",
        ":common",
        ":composite",
        ":quant",
        _CORE + ":composites",
        _CORE + "/transforms:defaults",
    ],
)

py_library(
    name = "all_ops",
    srcs = ["all_ops.py"],
    # copybara:uncomment type_checking = True,
    visibility = [
        "//litert:litert_python_internal_users",
        "//litert/vendors/apple_coreai/tools:__pkg__",
    ],
    deps = [
        ":composite",
        ":conv",
        ":elementwise",
        ":linalg",
        ":pool_resize",
        ":quant",
        ":reduce",
        ":shape",
        ":space_depth",
        _CORE + ":registry",
    ],
)

pytype_strict_contrib_test(
    name = "all_ops_test",
    srcs = ["all_ops_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":all_ops",
        _CORE + ":options",
        _CORE + ":registry",
        "@absl_py//absl/testing:absltest",
    ],
)
