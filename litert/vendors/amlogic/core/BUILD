# Copyright 2026 Amlogic, Inc.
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

load("@flatbuffers//:build_defs.bzl", "flatbuffer_cc_library")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = [
        "//visibility:private",
    ],
)

flatbuffer_cc_library(
    name = "adla_version_fbs",
    srcs = ["adla_version.fbs"],
    visibility = [
        "//ci/tools/python/wheel:__subpackages__",
        "//litert:__subpackages__",
    ],
)

cc_library(
    name = "adla_compiler_version",
    srcs = ["adla_compiler_version.cc"],
    hdrs = ["adla_compiler_version.h"],
    visibility = [
        "//ci/tools/python/wheel:__subpackages__",
        "//litert:__subpackages__",
    ],
    deps = [
        ":adla_version_fbs",
        "@flatbuffers//:runtime_cc",
    ],
)

# ---------------------------------------------------------------------------
# Runtime-only pieces used by LiteRtDispatch_Amlogic (inference).
# Must NOT depend on libcompiler_adla.so.
# ---------------------------------------------------------------------------
cc_library(
    name = "amlogic_dispatch_info",
    srcs = ["amlogic_dispatch_info.cc"],
    hdrs = ["amlogic_dispatch_info.h"],
    visibility = [
        "//ci/tools/python/wheel:__subpackages__",
        "//litert:__subpackages__",
    ],
)

# dlopen shim for libaml_compiler_core.so (function table, resolved at run
# time). Headers-only dependency on the SDK. The version query and a model
# compile both map libaml_compiler_core.so and its libcompiler_adla.so
# dependency.
cc_library(
    name = "aml_compiler_core_loader",
    tags = ["manual"],  # Needs @aml_npu_nn_runtime headers.
    srcs = ["aml_compiler_core_loader.cc"],
    hdrs = ["aml_compiler_core_loader.h"],
    deps = [
        "//litert/c/internal:litert_logging",
        "@aml_npu_nn_runtime//:headers",
    ],
    visibility = [
        "//ci/tools/python/wheel:__subpackages__",
        "//litert:__subpackages__",
    ],
)

cc_library(
    name = "amlogic_runtime_lib",
    tags = ["manual"],  # Needs @aml_npu_nn_runtime headers.
    srcs = [
        "nnsdk_func.cc",
    ],
    hdrs = [
        "nnsdk_func.h",
    ],
    deps = [
        "//litert/c/internal:litert_logging",
        "@aml_npu_nn_runtime//:nnsdk_headers",
    ],
    visibility = [
        "//ci/tools/python/wheel:__subpackages__",
        "//litert:__subpackages__",
    ],
)
