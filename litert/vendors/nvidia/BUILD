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

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//litert:__subpackages__"],
)

cc_library(
    name = "cache_layout",
    hdrs = ["cache_layout.h"],
    visibility = ["//visibility:public"],
    deps = [
        "//litert/c:litert_layout",
        "//litert/c:litert_tensor_buffer_types",
    ],
)

cc_library(
    name = "bytecode",
    srcs = ["bytecode.cc"],
    hdrs = [
        "bytecode.h",
        "decode_slots.h",
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/numeric:int128",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@farmhash_archive//:farmhash",
    ],
)

# CUDA virtual memory blocks. Linux only: the driver entry points are looked
# up with dlsym.
cc_library(
    name = "cuda_vmm",
    srcs = ["cuda_vmm.cc"],
    hdrs = ["cuda_vmm.h"],
    linkopts = select({
        "//litert:windows": [],
        "//conditions:default": ["-ldl"],
    }),
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/base:core_headers",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "cuda_vmm_test",
    srcs = ["cuda_vmm_test.cc"],
    tags = [
        "manual",
        "requires-gpu-sm90",
    ],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":cuda_vmm",
        "@com_google_googletest//:gtest_main",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_library(
    name = "memory_profile",
    srcs = ["memory_profile.cc"],
    hdrs = ["memory_profile.h"],
    deps = [
        "//litert/c/internal:litert_logging",
        "@local_cuda//:cuda_headers",
        "@local_cuda//:cuda_runtime",
    ],
)

cc_test(
    name = "bytecode_test",
    srcs = ["bytecode_test.cc"],
    deps = [
        ":bytecode",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "profiling_test",
    srcs = ["profiling_test.cc"],
    tags = ["manual"],
    target_compatible_with = select({
        "//litert:linux_x86_64": [],
        "//litert:windows": [],
        "//litert:linux_aarch64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":memory_profile",
        ":windows_compat",
        "//litert/vendors/nvidia/dispatch:dispatch_profiler",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "tensorrt_features",
    hdrs = ["tensorrt_features.h"],
    deps = ["@local_tensorrt_rtx//:tensorrt_rtx_headers"],
)

# The version of a TensorRT-RTX runtime against the version of the headers:
# the line that reports both and whether the pair may run. Free of TensorRT.
cc_library(
    name = "tensorrt_version",
    hdrs = ["tensorrt_version.h"],
)

cc_test(
    name = "tensorrt_version_test",
    srcs = ["tensorrt_version_test.cc"],
    deps = [
        ":tensorrt_version",
        "@com_google_googletest//:gtest_main",
    ],
)

# The TensorRT-RTX runtime library the process loaded: file, version, and the
# check the compiler plugin and the dispatch library run on it. Calls into the
# library, which the targets that depend on this link.
cc_library(
    name = "tensorrt_runtime",
    hdrs = ["tensorrt_runtime.h"],
    deps = [
        ":tensorrt_version",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "tensorrt_logger",
    hdrs = ["tensorrt_logger.h"],
    deps = [
        "//litert/c/internal:litert_logging",
        "@local_tensorrt_rtx//:tensorrt_rtx_headers",
    ],
)

cc_library(
    name = "windows_compat",
    hdrs = ["windows_compat.h"],
)

# The host buffers of the uploads to the device: page-locked, or pageable
# where the driver gives out no page-locked memory. Free of CUDA.
cc_library(
    name = "upload_buffer",
    hdrs = ["upload_buffer.h"],
)

cc_test(
    name = "upload_buffer_test",
    srcs = ["upload_buffer_test.cc"],
    deps = [
        ":upload_buffer",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "windows_compat_test",
    srcs = ["windows_compat_test.cc"],
    tags = [
        "nobuilder",
        "notap",
        "windows",
    ],
    target_compatible_with = ["@platforms//os:windows"],
    deps = [":windows_compat"],
)
