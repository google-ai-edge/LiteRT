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
    name = "google_tensor_backend",
    srcs = ["google_tensor_backend.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        ":target",
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/core:common",
        "//litert/python/aot/core:components",
        "//litert/python/aot/vendors:import_vendor",
    ],
)

py_library(
    name = "target",
    srcs = ["target.py"],
    # copybara:uncomment type_checking = True,
    deps = [
        "//litert/python/aot/core:aot_types",
    ],
)

py_test(
    name = "google_tensor_backend_test",
    srcs = ["google_tensor_backend_test.py"],
    target_compatible_with = select({
        "//litert:windows": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    # copybara:uncomment type_checking = True,
    deps = [
        ":google_tensor_backend",
        ":target",
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/core:common",
        "//litert/python/aot/core:components",
        "//litert/python/aot/core:test_common",
        "@absl_py//absl/testing:absltest",
    ],
)
