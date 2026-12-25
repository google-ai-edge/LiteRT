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

# Core of the Apple CoreAI ahead-of-time compiler: the SDK adapter, compiler
# options, dtype/quantization/layout helpers, the operator registry, composite
# helpers and the lowering of LiteRT IR subgraphs to CoreAI graphs. Operator
# translators live in the `ops` subpackage, IR passes in `transforms`.

load("@rules_python//python:py_library.bzl", "py_library")
load("//litert:version.bzl", "COREAI_CORE_VERSION")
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
    name = "coreai_adapter",
    srcs = ["coreai_adapter.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        "//third_party/py/coreai",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "coreai_adapter_test",
    srcs = ["coreai_adapter_test.py"],
    args = ["--coreai_core_version=" + COREAI_CORE_VERSION],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":coreai_adapter",
        "//third_party/py/numpy",
        "@absl_py//absl/flags",
        "@absl_py//absl/testing:absltest",
    ],
)

py_library(
    name = "layout",
    srcs = ["layout.py"],
    # copybara:uncomment type_checking = True,
)

pytype_strict_contrib_test(
    name = "layout_test",
    srcs = ["layout_test.py"],
    deps = [
        ":layout",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "options",
    srcs = ["options.py"],
    # copybara:uncomment type_checking = True,
    visibility = [
        "//litert:litert_python_internal_users",
        "//litert/vendors/apple_coreai/tools:__pkg__",
    ],
    deps = [
        ":layout",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "options_test",
    srcs = ["options_test.py"],
    deps = [
        ":layout",
        ":options",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "dtypes",
    srcs = ["dtypes.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":coreai_adapter",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "dtypes_test",
    srcs = ["dtypes_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":coreai_adapter",
        ":dtypes",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "quantization",
    srcs = ["quantization.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":coreai_adapter",
        ":dtypes",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "quantization_test",
    srcs = ["quantization_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":coreai_adapter",
        ":dtypes",
        ":quantization",
        "//litert/python/aot/vendors/apple_coreai/core/testing:tflite_model_builder",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "registry",
    srcs = ["registry.py"],
    # copybara:uncomment type_checking = True,
    visibility = [
        "//litert:litert_python_internal_users",
        "//litert/vendors/apple_coreai/tools:__pkg__",
    ],
    deps = [
        "//litert/python/litert_model",
        # copybara:uncomment "//third_party/py/flatbuffers",
    ],
)

pytype_strict_contrib_test(
    name = "registry_test",
    srcs = ["registry_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":registry",
        "@absl_py//absl/testing:absltest",
        "//litert/python/litert_model",
        # copybara:uncomment "//third_party/py/flatbuffers",
        "//tflite/python:schema_py",
    ],
)

py_library(
    name = "composites",
    srcs = ["composites.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":coreai_adapter",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "composites_test",
    srcs = ["composites_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":composites",
        ":coreai_adapter",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "fused_activation",
    srcs = ["fused_activation.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":coreai_adapter",
        ":dtypes",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "fused_activation_test",
    srcs = ["fused_activation_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":coreai_adapter",
        ":fused_activation",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "lowering",
    srcs = ["lowering.py"],
    # copybara:uncomment type_checking = True,
    visibility = [
        "//litert:litert_python_internal_users",
        "//litert/vendors/apple_coreai/tools:__pkg__",
    ],
    deps = [
        ":composites",
        ":coreai_adapter",
        ":dtypes",
        ":fused_activation",
        ":options",
        ":registry",
        "//litert/python/litert_model",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "lowering_test",
    srcs = ["lowering_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":composites",
        ":coreai_adapter",
        ":fused_activation",
        ":lowering",
        ":options",
        ":registry",
        "//litert/python/litert_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "pipeline",
    srcs = ["pipeline.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":options",
        ":registry",
        "//litert/python/litert_model",
    ],
)

pytype_strict_contrib_test(
    name = "pipeline_test",
    srcs = ["pipeline_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":options",
        ":pipeline",
        ":registry",
        "//litert/python/litert_model",
        "@absl_py//absl/testing:absltest",
    ],
)

py_library(
    name = "partition",
    srcs = ["partition.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        "//litert/python/litert_model",
        # copybara:uncomment "//third_party/py/flatbuffers",
        "//tflite/python:schema_py",
    ],
)

pytype_strict_contrib_test(
    name = "partition_test",
    srcs = ["partition_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":compiler",
        ":options",
        ":partition",
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/vendors/apple_coreai/core/testing:op_test_harness",
        "//litert/python/aot/vendors/apple_coreai/core/testing:tflite_model_builder",
        "//litert/python/litert_model",
        "//litert/python/litert_wrapper/compiled_model_wrapper:compiled_model",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
    ],
)

py_library(
    name = "compiler",
    srcs = ["compiler.py"],
    # copybara:uncomment type_checking = True,
    visibility = [
        "//litert:litert_python_internal_users",
        "//litert/vendors/apple_coreai/tools:__pkg__",
    ],
    deps = [
        ":composites",
        ":coreai_adapter",
        ":lowering",
        ":options",
        ":partition",
        ":pipeline",
        ":registry",
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/vendors/apple_coreai/core/ops:all_ops",
        "//litert/python/aot/vendors/apple_coreai/core/transforms:defaults",
        "//litert/python/aot/vendors/apple_coreai/core/transforms:ir_utils",
        "//litert/python/litert_model",
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema_py",
        "//litert/vendors/apple_coreai/tools:aimodel_device_compiler",
        "//litert/vendors/apple_coreai/tools:aimodel_manifest",
        "//litert/vendors/apple_coreai/tools:lcai_writer",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
    ],
)

pytype_strict_contrib_test(
    name = "compiler_test",
    srcs = ["compiler_test.py"],
    data = ["//litert/test:tflite_test_data"],
    shard_count = 4,
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":compiler",
        ":coreai_adapter",
        ":lowering",
        ":options",
        ":quantization",
        ":registry",
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/core:test_common",
        "//litert/python/aot/vendors/apple_coreai/core/ops:all_ops",
        "//litert/python/aot/vendors/apple_coreai/core/ops:shape",
        "//litert/python/aot/vendors/apple_coreai/core/testing:op_test_harness",
        "//litert/python/aot/vendors/apple_coreai/core/testing:tflite_model_builder",
        "//litert/python/aot/vendors/apple_coreai/core/transforms:defaults",
        "//litert/python/litert_model",
        "//litert/python/litert_wrapper/compiled_model_wrapper:compiled_model",
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema_py",
        "//litert/vendors/apple_coreai/tools:aimodel_device_compiler",
        "//litert/vendors/apple_coreai/tools:aimodel_manifest",
        "//litert/vendors/apple_coreai/tools:fake_coreai_build",
        "//litert/vendors/apple_coreai/tools:lcai_writer",
        "//tflite/python:schema_py",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)
