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

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
# copybara:uncomment load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//visibility:private"],
)

# The GPU implementation of the custom operator.
cc_library(
    name = "custom_scale_op",
    hdrs = ["custom_scale_op.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:op_api",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor_handle",
    ],
)

_MAIN_DEPS = [
    ":custom_scale_op",
    "@com_google_absl//absl/types:span",
    "//litert/cc:litert_common",
    "//litert/cc:litert_compiled_model",
    "//litert/cc:litert_environment",
    "//litert/cc:litert_environment_options",
    "//litert/cc:litert_options",
    "//ml_drift_delegate/delegate:ml_drift_custom_op_registry",
]

# A model with one `litert_custom_scale` node. It is generated from
# models/custom_scale.mlir.
_MODEL = "models/custom_scale.tflite"

# The GPU accelerator is linked in, so it is built from the same sources as the
# registry that the sample passes to it. A prebuilt accelerator does not work.
#
# This does not use litert_gpu_accelerator_deps(), because in the open-source
# build that macro links a source-built accelerator on Android only.
_GPU_ACCELERATOR_DEPS = select({
    "//litert/build_common:linux_gpu_enabled": [
        "//litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator",
        # copybara:uncomment "//third_party/vulkan_loader",
    ],
    "//litert/build_common:macos_gpu_enabled": [
        "//litert/runtime/accelerators/gpu:ml_drift_metal_accelerator",
    ],
    "//litert/build_common:ios_gpu_enabled": [
        "//litert/runtime/accelerators/gpu:ml_drift_metal_accelerator",
    ],
    # copybara:uncomment_begin(not tried in the open-source Windows build)
    # "//litert/build_common:windows_gpu_enabled": [
    # "//litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator",
    # ],
    # copybara:uncomment_end
    "//litert/build_common:android_gpu_enabled": [
        "//litert/runtime/accelerators/gpu:ml_drift_cl_gl_accelerator",
    ],
    "//conditions:default": [],
})

cc_binary(
    name = "gpu_custom_op",
    srcs = ["main.cc"],
    data = [_MODEL],
    deps = _MAIN_DEPS + _GPU_ACCELERATOR_DEPS,
)

# copybara:uncomment_begin(the test needs a GPU, which open-source CI does not have)
# # Runs the sample on a GPU. It passes if the sample exits with 0.
# cc_test(
#     name = "gpu_custom_op_test",
#     srcs = ["main.cc"],
#     args = ["$(rootpath %s)" % _MODEL],
#     data = [_MODEL],
#     env = {
#         "LITERT_DISABLE_OPENCL": "1",
#     },
#     tags = [
#         "requires-gpu-sm90-full",  # Vulkan/WebGPU: no driver on MIG
#     ],
#     deps = _MAIN_DEPS + _GPU_ACCELERATOR_DEPS,
# )
# copybara:uncomment_end
