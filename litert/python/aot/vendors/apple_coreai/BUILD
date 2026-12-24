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

load("@rules_python//python:py_library.bzl", "py_library")
load(
    "//litert/vendors/apple_coreai/build_defs:macos_py.bzl",
    "coreai_py_binary",
    "coreai_py_test",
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
    name = "target",
    srcs = ["target.py"],
    # copybara:uncomment type_checking = True,
    visibility = [
        "//litert:litert_python_internal_users",
        "//litert:litert_python_users",
    ],
    deps = [
        "//litert/python/aot/core:aot_types",
    ],
)

pytype_strict_contrib_test(
    name = "target_test",
    srcs = ["target_test.py"],
    deps = [
        ":target",
        "//litert/vendors/apple_coreai/tools:aimodel_device_compiler",
        "@absl_py//absl/testing:absltest",
    ],
)

py_library(
    name = "apple_coreai_backend",
    srcs = ["apple_coreai_backend.py"],
    # copybara:uncomment type_checking = True,
    visibility = [
        "//litert:litert_python_internal_users",
        "//litert:litert_python_users",
    ],
    deps = [
        ":target",
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/core:apply_plugin",
        "//litert/python/aot/core:components",
        "//litert/python/aot/vendors:import_vendor",
        "//litert/python/aot/vendors/apple_coreai/core:compiler",
        "//litert/python/aot/vendors/apple_coreai/core:fused_activation",
        "//litert/python/aot/vendors/apple_coreai/core:lowering",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/aot/vendors/apple_coreai/core:quantization",
        "//litert/python/litert_model",
        "//litert/vendors/apple_coreai/tools:aimodel_device_compiler",
    ],
)

pytype_strict_contrib_test(
    name = "apple_coreai_backend_test",
    srcs = ["apple_coreai_backend_test.py"],
    data = [
        "//litert/test:tflite_test_data",
        "//litert/vendors/apple_coreai/dispatch/testing:libLiteRtDispatch_AppleCoreAI_Test.so",
    ],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":apple_coreai_backend",
        ":target",
        "//litert/python/aot:aot_compile",
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/core:apply_plugin",
        "//litert/python/aot/core:common",
        "//litert/python/aot/core:components",
        "//litert/python/aot/core:test_common",
        "//litert/python/aot/vendors:import_vendor",
        "//litert/python/aot/vendors/apple_coreai/core:compiler",
        "//litert/python/aot/vendors/apple_coreai/core:coreai_adapter",
        "//litert/python/aot/vendors/apple_coreai/core:fused_activation",
        "//litert/python/aot/vendors/apple_coreai/core:lowering",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/aot/vendors/apple_coreai/core:quantization",
        "//litert/python/aot/vendors/apple_coreai/core/testing:op_test_harness",
        "//litert/python/aot/vendors/apple_coreai/core/testing:tflite_model_builder",
        "//litert/python/litert_model",
        "//litert/python/litert_wrapper/compiled_model_wrapper:compiled_model",
        "//litert/python/litert_wrapper/compiled_model_wrapper:options",
        "//litert/python/litert_wrapper/environment_wrapper:environment",
        "//litert/vendors/apple_coreai/tools:aimodel_device_compiler",
        "//litert/vendors/apple_coreai/tools:fake_coreai_build",
        "//litert/vendors/apple_coreai/tools:lcai_writer",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

# Runs `aot_compile` and then `CompiledModel` on the real CoreAI dispatch
# library, so it needs a Mac with macOS 27+ and is kept out of TAP and Forge
# (Linux) like the dispatch library itself. Build and run it on a Mac with
# `--config=darwin_arm64`.
pytype_strict_contrib_test(
    name = "apple_coreai_mac_e2e_test",
    srcs = ["apple_coreai_mac_e2e_test.py"],
    data = [
        "//litert/test:tflite_test_data",
        "//litert/vendors/apple_coreai/dispatch:libLiteRtDispatch_AppleCoreAI_dylib",
    ],
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":apple_coreai_backend",
        ":target",
        "//litert/python/aot:aot_compile",
        "//litert/python/aot/core:common",
        "//litert/python/aot/core:test_common",
        "//litert/python/aot/vendors/apple_coreai/core:compiler",
        "//litert/python/litert_model",
        "//litert/python/litert_wrapper/compiled_model_wrapper:compiled_model",
        "//litert/python/litert_wrapper/compiled_model_wrapper:options",
        "//litert/python/litert_wrapper/environment_wrapper:environment",
        "//third_party/py/numpy",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

pytype_strict_contrib_test(
    name = "apple_coreai_opt_in_test",
    srcs = ["apple_coreai_opt_in_test.py"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    deps = [
        ":apple_coreai_backend",  # buildcleaner: keep
        ":target",
        "//litert/python/aot:aot_compile",
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/core:apply_plugin",
        "//litert/python/aot/vendors:import_vendor",
        "//litert/python/aot/vendors/apple_coreai/core/testing:tflite_model_builder",
        "@absl_py//absl/testing:absltest",
    ],
)

py_library(
    name = "specialize_tflite_lib",
    srcs = ["specialize_tflite.py"],
    # copybara:uncomment # copybara:uncomment type_checking = True,
    deps = [
        "//litert/python/aot/vendors/apple_coreai/core:compiler",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/litert_model",
        "//litert/vendors/apple_coreai/tools:aimodel_device_compiler",
        "//litert/vendors/apple_coreai/tools:lcai_writer",
        "@absl_py//absl:app",
        "@absl_py//absl/flags",
    ],
)

coreai_py_binary(
    name = "specialize_tflite",
    srcs = ["specialize_tflite.py"],
    main = "specialize_tflite.py",
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    # copybara:uncomment # copybara:uncomment type_checking = True,
    visibility = ["//litert:litert_internal_users"],
    deps = [":specialize_tflite_lib"],
)

coreai_py_test(
    name = "specialize_tflite_test",
    srcs = ["specialize_tflite_test.py"],
    data = ["//litert/test:tflite_test_data"],
    target_compatible_with = _TEST_TARGET_COMPATIBLE_WITH,
    # copybara:uncomment # copybara:uncomment type_checking = True,
    deps = [
        ":specialize_tflite_lib",
        "//litert/python/aot/core:test_common",
        "//litert/python/aot/vendors/apple_coreai/core:compiler",
        "//litert/python/aot/vendors/apple_coreai/core:options",
        "//litert/python/litert_model",
        "//litert/vendors/apple_coreai/tools:fake_coreai_build",
        "@absl_py//absl:app",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:flagsaver",
    ],
)
