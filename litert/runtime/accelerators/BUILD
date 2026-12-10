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

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:litert_internal_users"],
)

cc_library(
    name = "auto_registration",
    srcs = ["auto_registration.cc"],
    hdrs = ["auto_registration.h"],
    deps = [
        ":cpu_registry",
        ":gpu_registry",
        ":npu_registry",
        ":webnn_registry",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options",
        "//litert/c/internal:litert_accelerator_registration",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/core:environment",
    ],
)

cc_library(
    name = "accelerator_implementation_helper",
    hdrs = ["accelerator_implementation_helper.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_accelerator_registration",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "registration_helper",
    srcs = ["registration_helper.cc"],
    hdrs = ["registration_helper.h"],
    deps = [
        ":accelerator_implementation_helper",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_accelerator_def",
        "//litert/c/internal:litert_accelerator_registration",
        "//litert/c/internal:litert_custom_tensor_buffer_handlers_def",
        "//litert/c/internal:litert_tensor_buffer_registry_header",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_shared_library",
        "//litert/core:environment",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "registration_helper_test",
    srcs = ["registration_helper_test.cc"],
    deps = [
        ":registration_helper",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_options",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_accelerator_def",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/internal:litert_tensor_buffer_registry",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/core:environment",
        "//litert/runtime:tensor_buffer",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "cpu_registry",
    srcs = ["cpu_registry.cc"],
    hdrs = ["cpu_registry.h"],
    copts = select({
        "//litert/build_common:litert_disable_cpu": [],
        "//conditions:default": [
            "-DLITERT_USE_XNNPACK",
        ],
    }) + select({
        "//litert/build_common:litert_enable_ynnpack": [
            "-DLITERT_HAS_YNNPACK",
        ],
        "//conditions:default": [],
    }),
    deps = [
        ":registration_helper",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_accelerator_def",
        "//litert/c/internal:litert_logging",
    ] + select({
        "//litert/build_common:litert_disable_cpu": [],
        "//conditions:default": [
            "//litert/runtime/accelerators/xnnpack:xnnpack_accelerator",
        ],
    }) + select({
        "//litert/build_common:litert_enable_ynnpack": [
            "//litert/runtime/accelerators/ynnpack:ynnpack_accelerator",
        ],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "gpu_static_registry",
    hdrs = ["gpu_static_registry.h"],
    deps = [
        "//litert/c/internal:litert_accelerator_def",
    ],
)

cc_library(
    name = "gpu_registry",
    srcs = ["gpu_registry.cc"],
    hdrs = ["gpu_registry.h"],
    deps = [
        ":gpu_static_registry",
        ":registration_helper",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options",
        "//litert/c/internal:litert_accelerator_def",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/core:environment",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "npu_registry",
    srcs = ["npu_registry.cc"],
    hdrs = ["npu_registry.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
    ] + select({
        "//litert/build_common:build_include_npu_enabled": [
            "//litert/runtime/accelerators/dispatch:dispatch_accelerator",
        ],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "webnn_registry",
    srcs = ["webnn_registry.cc"],
    hdrs = ["webnn_registry.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/core:environment",
    ],
)

cc_binary(
    name = "fake_webgpu_accelerator.so",
    testonly = 1,
    srcs = ["fake_gpu_accelerators.cc"],
    copts = ["-DFAKE_WEBGPU"],
    linkshared = 1,
    tags = [
        "manual",
        "noios",
        "nomacos",
        "nowindows",
    ],
    target_compatible_with = select({
        "@platforms//os:android": [],
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_accelerator_def",
        "//litert/c/internal:litert_runtime_context_header",
    ],
)

cc_binary(
    name = "fake_opencl_accelerator.so",
    testonly = 1,
    srcs = ["fake_gpu_accelerators.cc"],
    linkshared = 1,
    tags = [
        "manual",
        "noios",
        "nomacos",
        "nowindows",
    ],
    target_compatible_with = select({
        "@platforms//os:android": [],
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_accelerator_def",
        "//litert/c/internal:litert_runtime_context_header",
    ],
)

cc_binary(
    name = "fake_unsupported_accelerator.so",
    testonly = 1,
    srcs = ["fake_gpu_accelerators.cc"],
    copts = ["-DFAKE_UNSUPPORTED"],
    linkshared = 1,
    tags = [
        "manual",
        "noios",
        "nomacos",
        "nowindows",
    ],
    target_compatible_with = select({
        "@platforms//os:android": [],
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_accelerator_def",
        "//litert/c/internal:litert_runtime_context_header",
    ],
)

cc_test(
    name = "gpu_registry_test",
    srcs = ["gpu_registry_test.cc"],
    data = [
        ":fake_opencl_accelerator.so",
        ":fake_unsupported_accelerator.so",
        ":fake_webgpu_accelerator.so",
    ],
    tags = [
        "noios",
        "nomacos",
        "nowindows",
    ],
    target_compatible_with = select({
        "@platforms//os:android": [],
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":gpu_registry",
        ":gpu_static_registry",
        "@com_google_googletest//:gtest_main",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options",
        "//litert/c/internal:litert_accelerator_def",
        "//litert/c/internal:litert_runtime_context_header",
        # Required at link time by :registration_helper when not linking full libLiteRt.so.
        "//litert/c/internal:litert_tensor_buffer_registry",
        "//litert/cc:litert_expected",
        "//litert/core:environment",
        "//litert/test:common",
    ],
)
