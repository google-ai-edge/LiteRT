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
load(
    "//litert/vendors/apple_coreai/build_defs:macos_py.bzl",
    pytype_strict_binary = "coreai_pytype_strict_binary",
    pytype_strict_contrib_test = "coreai_pytype_strict_contrib_test",
)

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:litert_python_internal_users"],
)

_NON_WINDOWS = select({
    "//litert:windows": ["@platforms//:incompatible"],
    "//conditions:default": [],
})

py_library(
    name = "aot_compile",
    srcs = ["aot_compile.py"],
    # copybara:uncomment type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        ":prepare_for_npu",
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/core:apply_plugin",
        "//litert/python/aot/core:components",
        "//litert/python/aot/core:mlir_transforms",
        "//litert/python/aot/vendors:import_vendor",
    ],
)

py_library(
    name = "aot_compile_cli",
    srcs = ["aot_compile_cli.py"],
    target_compatible_with = _NON_WINDOWS,
    # copybara:uncomment type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        ":aot_compile",
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/vendors",  # buildcleaner: keep
        "//litert/python/aot/vendors:fallback_backend",
        "//litert/python/aot/vendors:import_vendor",
        "//litert/python/aot/vendors/apple_coreai:apple_coreai_backend",  # buildcleaner: keep
        "//litert/python/aot/vendors/apple_coreai:target",
        "//litert/python/aot/vendors/google_tensor:target",
        "//litert/python/aot/vendors/intel_openvino:target",
        "//litert/python/aot/vendors/mediatek:target",
        "//litert/python/aot/vendors/qualcomm:target",
        "//litert/python/aot/vendors/samsung:target",
    ],
)

py_library(
    name = "aot_compile_main_lib",
    srcs = ["aot_compile_main.py"],
    target_compatible_with = _NON_WINDOWS,
    # copybara:uncomment type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        ":aot_compile_cli",
        "@absl_py//absl:app",
        "@absl_py//absl/flags",
    ],
)

pytype_strict_binary(
    name = "aot_compile_main",
    srcs = ["aot_compile_main.py"],
    main = "aot_compile_main.py",
    target_compatible_with = _NON_WINDOWS,
    visibility = ["//visibility:public"],
    deps = [
        ":aot_compile_main_lib",
    ],
)

pytype_strict_contrib_test(
    name = "aot_compile_main_test",
    srcs = ["aot_compile_main_test.py"],
    data = [
        "//litert/test:testdata/add_simple.tflite",
    ],
    # San builds result in too large of a build (vendor data deps).
    tags = [
        "noasan",
        "nosan",
    ],
    target_compatible_with = _NON_WINDOWS,
    deps = [
        ":aot_compile_main_lib",
        "//litert/python/aot/core:common",
        "//litert/python/aot/vendors:fallback_backend",
        "//litert/python/aot/vendors:import_vendor",
        "//litert/vendors/apple_coreai/tools:fake_coreai_build",
        "@absl_py//absl:app",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:flagsaver",
        "@absl_py//absl/testing:parameterized",
    ],
)

pytype_strict_contrib_test(
    name = "aot_compile_test",
    srcs = ["aot_compile_test.py"],
    data = [
        "//litert/test:testdata/mobilenet_v2_1.0_224.tflite",
        "//litert/test:testdata/torchaudio_conformer.tflite",
    ],
    # Re-enable sans once test libs can be linked in a sans friendly way.
    tags = [
        "manual",
        "noasan",
        "nomsan",
        "nosan",
        "notap",
        "notsan",
    ],
    target_compatible_with = select({
        "//litert:windows": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    deps = [
        ":aot_compile",
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/core:common",
        "//litert/python/aot/core:test_common",
        "//litert/python/aot/vendors/mediatek:target",
        "//litert/python/aot/vendors/qualcomm:target",
        "//litert/python/aot/vendors/samsung:target",
        "@absl_py//absl/testing:absltest",
    ],
)

py_library(
    name = "prepare_for_npu",
    srcs = ["prepare_for_npu.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/core:common",
        "//litert/python/aot/core:components",
        "//litert/python/aot/vendors",  # buildcleaner: keep
        "//litert/python/aot/vendors:import_vendor",
        "@tqdm",
    ],
)

pytype_strict_contrib_test(
    name = "prepare_for_npu_test",
    srcs = ["prepare_for_npu_test.py"],
    target_compatible_with = select({
        "//litert:windows": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    deps = [
        ":prepare_for_npu",
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/core:common",
        "//litert/python/aot/core:components",
        "//litert/python/aot/core:test_common",
        "//litert/python/aot/vendors/example:example_backend",
        "@absl_py//absl/testing:absltest",
    ],
)
