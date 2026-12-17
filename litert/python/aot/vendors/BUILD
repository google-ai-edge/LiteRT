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
    default_visibility = ["//litert:litert_python_internal_users"],
)

py_test(
    name = "import_vendor_test",
    srcs = ["import_vendor_test.py"],
    target_compatible_with = select({
        "//litert:windows": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    # copybara:uncomment type_checking = True,
    deps = [
        ":import_vendor",
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/vendors/example:example_backend",
        "@absl_py//absl/testing:absltest",
    ],
)

py_library(
    name = "import_vendor",
    srcs = ["import_vendor.py"],
    # copybara:uncomment type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        ":fallback_backend",
        "//litert/python/aot/core:aot_types",
    ],
)

py_library(
    name = "vendors",
    srcs = ["__init__.py"],
    # copybara:uncomment type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        "//litert/python/aot/vendors/example:example_backend",  # buildcleaner: keep
        "//litert/python/aot/vendors/google_tensor:google_tensor_backend",  # buildcleaner: keep
        "//litert/python/aot/vendors/intel_openvino:intel_openvino_backend",  # buildcleaner: keep
        "//litert/python/aot/vendors/mediatek:mediatek_backend",  # buildcleaner: keep
        "//litert/python/aot/vendors/qualcomm:qualcomm_backend",  # buildcleaner: keep
        "//litert/python/aot/vendors/samsung:samsung_backend",  # buildcleaner: keep
    ],
)

py_library(
    name = "fallback_backend",
    srcs = ["fallback_backend.py"],
    # copybara:uncomment type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        "//litert/python/aot/core:aot_types",
        "//litert/python/aot/core:components",
    ],
)
