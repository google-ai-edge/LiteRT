# Copyright 2026 The ML Drift Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

load("@ml_drift//ml_drift/common/kernels/tests:mld_kernel_test.bzl", "mld_kernel_test")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_cc//cc:objc_library.bzl", "objc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = [
        "//third_party/odml/infra/ml_drift_delegate:__subpackages__",
        "//ml_drift_delegate/delegate:__subpackages__",
        "//ml_drift_delegate/tflite:__subpackages__",
        "//tensor:__subpackages__",
        # copybara:uncomment "//third_party/py/ai_edge_jax/generative/backends/cpu_gpu/compat:__subpackages__",
    ],
)

cc_library(
    name = "tiled_quantized_fully_connected_kernel",
    srcs = ["tiled_quantized_fully_connected_kernel.cc"],
    hdrs = ["tiled_quantized_fully_connected_kernel.h"],
    deps = [
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/kernels:fully_connected_util",
        "@ml_drift//ml_drift/common/task:compiler_options",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
        "@ml_drift//ml_drift/common/task:util",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_library(
    name = "add_values_to_cache_parser",
    srcs = ["add_values_to_cache_parser.cc"],
    hdrs = ["add_values_to_cache_parser.h"],
    deps = [
        "//ml_drift_delegate/tflite:model_builder_helper",
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite:builtin_ops",
        "//tflite/c:common",
        "//tflite/kernels:kernel_util",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
    ],
)

cc_library(
    name = "add_values_to_cache_kernel",
    srcs = ["add_values_to_cache_kernel.cc"],
    hdrs = ["add_values_to_cache_kernel.h"],
    deps = [
        ":add_values_to_cache_parser",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:buffer_desc",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_library(
    name = "runtime_batched_matmul_parser",
    srcs = ["runtime_batched_matmul_parser.cc"],
    hdrs = ["runtime_batched_matmul_parser.h"],
    deps = [
        ":add_values_to_cache_parser",
        "//ml_drift_delegate/tflite:model_builder_helper",
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite/c:common",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_library(
    name = "runtime_batched_matmul_kernel",
    srcs = ["runtime_batched_matmul_kernel.cc"],
    hdrs = ["runtime_batched_matmul_kernel.h"],
    deps = [
        ":runtime_batched_matmul_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_library(
    name = "moe_experts_parser",
    srcs = ["moe_experts_parser.cc"],
    hdrs = ["moe_experts_parser.h"],
    deps = [
        "//ml_drift_delegate/tflite:model_builder_helper",
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite:builtin_ops",
        "//tflite/c:common",
        "//tflite/kernels:kernel_util",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_library(
    name = "moe_experts_kernel",
    srcs = ["moe_experts_kernel.cc"],
    hdrs = ["moe_experts_kernel.h"],
    deps = [
        ":moe_experts_parser",
        "//ml_drift_delegate/delegate/composite/ir:moe_experts_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:gpu_model_builder_moe_util",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/kernels:elementwise",
        "@ml_drift//ml_drift/common/kernels/special:experts_remap",
        "@ml_drift//ml_drift/common/task:buffer_desc",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_test(
    name = "moe_experts_kernel_test",
    srcs = ["moe_experts_kernel_test.cc"],
    deps = [
        ":moe_experts_kernel",
        ":moe_experts_parser",
        "//ml_drift_delegate/delegate/composite/ir:moe_experts_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:access_type",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:gpu_model_cc_fbs",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:gpu_tensor",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
    ],
)

mld_kernel_test(
    name = "moe_experts_kernel_gpu_test",
    srcs = ["moe_experts_kernel_gpu_test.cc"],
    platforms = [
        "opencl",
        "webgpu",
    ],
    deps = [
        ":moe_experts_kernel",
        "//ml_drift_delegate/delegate/composite/ir:moe_experts_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
    ],
)

cc_library(
    name = "rope_parser",
    srcs = ["rope_parser.cc"],
    hdrs = ["rope_parser.h"],
    deps = [
        "//ml_drift_delegate/tflite:model_builder_helper",
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite/c:c_api_types",
        "//tflite/c:common",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
    ],
)

cc_library(
    name = "sdpa_transposed_support",
    srcs = ["sdpa_transposed_support.cc"],
    hdrs = ["sdpa_transposed_support.h"],
    deps = [
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:shape",
    ],
)

cc_test(
    name = "sdpa_transposed_support_test",
    srcs = ["sdpa_transposed_support_test.cc"],
    deps = [
        ":sdpa_transposed_support",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:shape",
    ],
)

cc_library(
    name = "sdpa_kernel",
    srcs = ["sdpa_kernel.cc"],
    hdrs = ["sdpa_kernel.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/kernels/special:conv_softmax_conv",
        "@ml_drift//ml_drift/common/task:compiler_options",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
    ],
)

mld_kernel_test(
    name = "sdpa_kernel_test",
    srcs = ["sdpa_kernel_test.cc"],
    platforms = [
        "opencl",
        "webgpu",
    ],
    deps = [
        ":sdpa_kernel",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
    ],
)

objc_library(
    name = "sdpa_kernel_test_objc_lib",
    testonly = True,
    srcs = [
        "sdpa_kernel_test.cc",
        "@ml_drift//ml_drift/common/kernels/tests:kernel_test.h",
        "@ml_drift//ml_drift/common/kernels/tests:metal_kernel_test.mm",
    ],
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":sdpa_kernel",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
        "@ml_drift//ml_drift/metal/testing:test_util",
    ],
)

cc_test(
    name = "sdpa_kernel_test_mac",
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    deps = [
        ":sdpa_kernel_test_objc_lib",
    ],
)

cc_library(
    name = "sdpa_transposed_parser",
    srcs = ["sdpa_transposed_parser.cc"],
    hdrs = ["sdpa_transposed_parser.h"],
    deps = [
        ":add_values_to_cache_parser",
        ":runtime_batched_matmul_parser",
        ":sdpa_transposed_support",
        "//ml_drift_delegate/tflite:model_builder_helper",
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite/c:common",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_library(
    name = "sdpa_transposed_kernel",
    srcs = ["sdpa_transposed_kernel.cc"],
    hdrs = ["sdpa_transposed_kernel.h"],
    deps = [
        ":sdpa_transposed_parser",
        ":sdpa_transposed_support",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

mld_kernel_test(
    name = "sdpa_transposed_kernel_test",
    srcs = ["sdpa_transposed_kernel_test.cc"],
    platforms = [
        "opencl",
        "webgpu",
    ],
    deps = [
        ":add_values_to_cache_kernel",
        ":add_values_to_cache_parser",
        ":sdpa_transposed_kernel",
        ":sdpa_transposed_parser",
        ":sdpa_transposed_support",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
        "@ml_drift//ml_drift/common/task:tuning_type",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

# The Mac test targets are defined separately from mld_kernel_test to tag the
# objc_library and cc_test with "manual", "notap", and "nobuilder". This prevents
# non-Apple presubmits (TAP on Linux) from failing during target analysis due to
# objc_library not being supported on non-Apple platforms, while still allowing
# explicit test execution with:
# bazel test -c opt --config=darwin_arm64 //third_party/odml/litert/ml_drift/delegate/composite:sdpa_transposed_kernel_test_mac
objc_library(
    name = "sdpa_transposed_kernel_test_objc_lib",
    testonly = True,
    srcs = [
        "sdpa_transposed_kernel_test.cc",
        "@ml_drift//ml_drift/common/kernels/tests:kernel_test.h",
        "@ml_drift//ml_drift/common/kernels/tests:metal_kernel_test.mm",
    ],
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":add_values_to_cache_kernel",
        ":add_values_to_cache_parser",
        ":sdpa_transposed_kernel",
        ":sdpa_transposed_parser",
        ":sdpa_transposed_support",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
        "@ml_drift//ml_drift/common/task:tuning_type",
        "@ml_drift//ml_drift/common/task:weights_layout",
        "@ml_drift//ml_drift/metal/testing:test_util",
    ],
)

cc_test(
    name = "sdpa_transposed_kernel_test_mac",
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    deps = [
        ":sdpa_transposed_kernel_test_objc_lib",
    ],
)

cc_library(
    name = "glu_parser",
    srcs = ["glu_parser.cc"],
    hdrs = ["glu_parser.h"],
    deps = [
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite/c:common",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:model",
    ],
)

cc_library(
    name = "glu_kernel",
    srcs = ["glu_kernel.cc"],
    hdrs = ["glu_kernel.h"],
    deps = [
        ":glu_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_library(
    name = "l2_clip_parser",
    srcs = ["l2_clip_parser.cc"],
    hdrs = ["l2_clip_parser.h"],
    deps = [
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite/c:common",
        "//tflite/kernels:kernel_util",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:model",
    ],
)

cc_library(
    name = "l2_clip_kernel",
    srcs = ["l2_clip_kernel.cc"],
    hdrs = ["l2_clip_kernel.h"],
    deps = [
        ":l2_clip_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor_handle",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_library(
    name = "short_conv_step_parser",
    srcs = ["short_conv_step_parser.cc"],
    hdrs = ["short_conv_step_parser.h"],
    deps = [
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite/c:common",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:model",
    ],
)

cc_library(
    name = "short_conv_step_kernel",
    srcs = ["short_conv_step_kernel.cc"],
    hdrs = ["short_conv_step_kernel.h"],
    deps = [
        ":short_conv_step_parser",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor_handle",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_library(
    name = "kronecker_rotation_kernel",
    srcs = ["kronecker_rotation_kernel.cc"],
    hdrs = ["kronecker_rotation_kernel.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
    ],
)

cc_library(
    name = "qkv_norm_rope_parser",
    srcs = ["qkv_norm_rope_parser.cc"],
    hdrs = ["qkv_norm_rope_parser.h"],
    deps = [
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite/c:common",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:model",
    ],
)

alias(
    name = "qwen3_qkv_norm_rope_parser",
    actual = ":qkv_norm_rope_parser",
)

cc_library(
    name = "fuse_qkv_norm_rope",
    srcs = ["fuse_qkv_norm_rope.cc"],
    hdrs = ["fuse_qkv_norm_rope.h"],
    deps = [
        ":qkv_norm_rope_parser",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_test(
    name = "fuse_qkv_norm_rope_test",
    srcs = ["fuse_qkv_norm_rope_test.cc"],
    deps = [
        ":fuse_qkv_norm_rope",
        ":qkv_norm_rope_parser",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_library(
    name = "fuse_short_conv_step",
    srcs = ["fuse_short_conv_step.cc"],
    hdrs = ["fuse_short_conv_step.h"],
    deps = [
        ":short_conv_step_parser",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_test(
    name = "fuse_short_conv_step_test",
    srcs = ["fuse_short_conv_step_test.cc"],
    deps = [
        ":fuse_short_conv_step",
        ":short_conv_step_parser",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_library(
    name = "fuse_sdpa_transposed_reshape",
    srcs = ["fuse_sdpa_transposed_reshape.cc"],
    hdrs = ["fuse_sdpa_transposed_reshape.h"],
    deps = [
        ":sdpa_transposed_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
    ],
)

cc_test(
    name = "fuse_sdpa_transposed_reshape_test",
    srcs = ["fuse_sdpa_transposed_reshape_test.cc"],
    deps = [
        ":fuse_sdpa_transposed_reshape",
        ":sdpa_transposed_parser",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
    ],
)

cc_library(
    name = "graph_transform_utils",
    srcs = ["graph_transform_utils.cc"],
    hdrs = ["graph_transform_utils.h"],
    deps = [
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings:string_view",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_test(
    name = "graph_transform_utils_test",
    srcs = ["graph_transform_utils_test.cc"],
    deps = [
        ":graph_transform_utils",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
    ],
)

cc_library(
    name = "fuse_split_sdpa_cache_update",
    srcs = ["fuse_split_sdpa_cache_update.cc"],
    hdrs = ["fuse_split_sdpa_cache_update.h"],
    deps = [
        ":add_values_to_cache_parser",
        ":fused_sdpa_cache_update_parser",
        ":graph_transform_utils",
        ":runtime_batched_matmul_parser",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings:string_view",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_test(
    name = "fuse_split_sdpa_cache_update_test",
    srcs = ["fuse_split_sdpa_cache_update_test.cc"],
    deps = [
        ":add_values_to_cache_parser",
        ":custom_transformations",
        ":fuse_split_sdpa_cache_update",
        ":fused_sdpa_cache_update_parser",
        ":litert_op_selector",
        ":runtime_batched_matmul_parser",
        "//ml_drift_delegate/delegate:delegate_options",
        "//ml_drift_delegate/delegate/composite/ir:litert_op_selector",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_util",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:ir_model_util",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_library(
    name = "router_topk",
    srcs = ["router_topk.cc"],
    hdrs = ["router_topk.h"],
    deps = [
        ":moe_experts_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tuning_type",
    ],
)

cc_library(
    name = "router_topk_test_graph",
    testonly = True,
    hdrs = ["router_topk_test_graph.h"],
    deps = [
        ":litert_op_selector",
        ":moe_experts_parser",
        ":router_topk",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_util",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
    ],
)

cc_test(
    name = "router_topk_test",
    srcs = ["router_topk_test.cc"],
    deps = [
        ":custom_transformations",
        ":router_topk",
        ":router_topk_test_graph",
        "//ml_drift_delegate/delegate:delegate_options",
        "//ml_drift_delegate/tflite:model_builder",
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:stub_tflite_context",
        "//tflite:builtin_ops",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
        "@ml_drift//ml_drift/common/transformations:model_transformations",
    ],
)

objc_library(
    name = "router_topk_metal_test_lib",
    testonly = True,
    srcs = ["router_topk_metal_test.mm"],
    sdk_frameworks = ["Metal"],  # copybara:comment
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":router_topk_test_graph",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:model_hints",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/metal:environment",
        "@ml_drift//ml_drift/metal:inference_context",
        "@ml_drift//ml_drift/metal:inference_context_cc_fbs",
        "@ml_drift//ml_drift/metal:metal_spatial_tensor",
    ],
    alwayslink = True,
)

cc_test(
    name = "router_topk_metal_test",
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":router_topk_metal_test_lib",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "fp32_sin_cos_kernel",
    srcs = ["fp32_sin_cos_kernel.cc"],
    hdrs = ["fp32_sin_cos_kernel.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_library(
    name = "fuse_fp32_sin_cos",
    srcs = ["fuse_fp32_sin_cos.cc"],
    hdrs = ["fuse_fp32_sin_cos.h"],
    deps = [
        ":fp32_sin_cos_kernel",
        ":graph_transform_utils",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_test(
    name = "fuse_fp32_sin_cos_test",
    srcs = ["fuse_fp32_sin_cos_test.cc"],
    deps = [
        ":custom_transformations",
        ":fp32_sin_cos_kernel",
        ":fuse_fp32_sin_cos",
        ":litert_op_selector",
        "//ml_drift_delegate/delegate:delegate_options",
        "//ml_drift_delegate/delegate/composite/ir:litert_op_selector",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_util",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:ir_model_util",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

mld_kernel_test(
    name = "fp32_sin_cos_kernel_test",
    srcs = ["fp32_sin_cos_kernel_test.cc"],
    platforms = [
        "opencl",
        "pelong",
        # copybara:uncomment "vulkan",
        "webgpu",
    ],
    deps = [
        ":fp32_sin_cos_kernel",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
    ],
)

objc_library(
    name = "fp32_sin_cos_kernel_test_objc_lib",
    testonly = True,
    srcs = [
        "fp32_sin_cos_kernel_test.cc",
        "@ml_drift//ml_drift/common/kernels/tests:kernel_test.h",
        "@ml_drift//ml_drift/common/kernels/tests:metal_kernel_test.mm",
    ],
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":fp32_sin_cos_kernel",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
        "@ml_drift//ml_drift/metal/testing:test_util",
    ],
)

cc_test(
    name = "fp32_sin_cos_kernel_test_mac",
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    deps = [
        ":fp32_sin_cos_kernel_test_objc_lib",
    ],
)

cc_library(
    name = "custom_transformations",
    srcs = ["custom_transformations.cc"],
    hdrs = ["custom_transformations.h"],
    deps = [
        ":decode_reshapes",
        ":fuse_fp32_sin_cos",
        ":fuse_qkv_norm_rope",
        ":fuse_sdpa_transposed_reshape",
        ":fuse_short_conv_step",
        ":fuse_split_sdpa_cache_update",
        ":router_topk",
        "//ml_drift_delegate/delegate:delegate_options",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
    ],
)

cc_library(
    name = "decode_reshapes",
    srcs = ["decode_reshapes.cc"],
    hdrs = ["decode_reshapes.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/kernels:top_k",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_library(
    name = "decode_reshapes_test_graph",
    testonly = True,
    hdrs = ["decode_reshapes_test_graph.h"],
    deps = [
        ":custom_transformations",
        ":litert_op_selector",
        "//ml_drift_delegate/delegate:delegate_options",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_util",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
    ],
)

cc_test(
    name = "decode_reshapes_test",
    srcs = ["decode_reshapes_test.cc"],
    deps = [
        ":decode_reshapes",
        ":decode_reshapes_test_graph",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

objc_library(
    name = "decode_reshapes_metal_test_lib",
    testonly = True,
    srcs = ["decode_reshapes_metal_test.mm"],
    sdk_frameworks = ["Metal"],  # copybara:comment
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":decode_reshapes_test_graph",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/metal:environment",
        "@ml_drift//ml_drift/metal:inference_context",
    ],
    alwayslink = True,
)

cc_test(
    name = "decode_reshapes_metal_test",
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":decode_reshapes_metal_test_lib",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "qkv_norm_rope_kernel",
    srcs = ["qkv_norm_rope_kernel.cc"],
    hdrs = ["qkv_norm_rope_kernel.h"],
    deps = [
        ":qkv_norm_rope_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
    ],
)

alias(
    name = "qwen3_qkv_norm_rope_kernel",
    actual = ":qkv_norm_rope_kernel",
)

mld_kernel_test(
    name = "qkv_norm_rope_kernel_test",
    srcs = ["qkv_norm_rope_kernel_test.cc"],
    platforms = [
        "opencl",
        "webgpu",
    ],
    deps = [
        ":qkv_norm_rope_kernel",
        ":qkv_norm_rope_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
    ],
)

objc_library(
    name = "qkv_norm_rope_kernel_test_objc_lib",
    testonly = True,
    srcs = [
        "qkv_norm_rope_kernel_test.cc",
        "@ml_drift//ml_drift/common/kernels/tests:kernel_test.h",
        "@ml_drift//ml_drift/common/kernels/tests:metal_kernel_test.mm",
    ],
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":qkv_norm_rope_kernel",
        ":qkv_norm_rope_parser",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
        "@ml_drift//ml_drift/metal/testing:test_util",
    ],
)

cc_test(
    name = "qkv_norm_rope_kernel_test_mac",
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":qkv_norm_rope_kernel_test_objc_lib",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "gated_delta_update_parser",
    srcs = ["gated_delta_update_parser.cc"],
    hdrs = ["gated_delta_update_parser.h"],
    deps = [
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite/c:c_api_types",
        "//tflite/c:common",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:model",
    ],
)

cc_library(
    name = "gated_delta_update_kernel",
    srcs = ["gated_delta_update_kernel.cc"],
    hdrs = ["gated_delta_update_kernel.h"],
    deps = [
        ":gated_delta_update_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:tensor_handle",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
    ],
)

mld_kernel_test(
    name = "gated_delta_update_kernel_test",
    srcs = ["gated_delta_update_kernel_test.cc"],
    platforms = [
        "opencl",
        "webgpu",
    ],
    deps = [
        ":gated_delta_update_kernel",
        ":gated_delta_update_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/kernels:elementwise",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
    ],
)

# The Mac test targets are defined separately from mld_kernel_test to tag the
# objc_library and cc_test with "manual", "notap", and "nobuilder" (see
# short_conv_step_kernel_test_mac). Run with:
# bazel test -c opt --config=darwin_arm64 //third_party/odml/litert/ml_drift/delegate/composite:gated_delta_update_kernel_test_mac
objc_library(
    name = "gated_delta_update_kernel_test_objc_lib",
    testonly = True,
    srcs = [
        "gated_delta_update_kernel_test.cc",
        "@ml_drift//ml_drift/common/kernels/tests:kernel_test.h",
        "@ml_drift//ml_drift/common/kernels/tests:metal_kernel_test.mm",
    ],
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":gated_delta_update_kernel",
        ":gated_delta_update_parser",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/kernels:elementwise",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
        "@ml_drift//ml_drift/metal/testing:test_util",
    ],
)

cc_test(
    name = "gated_delta_update_kernel_test_mac",
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    deps = [
        ":gated_delta_update_kernel_test_objc_lib",
    ],
)

cc_library(
    name = "fused_sdpa_cache_update_parser",
    srcs = ["fused_sdpa_cache_update_parser.cc"],
    hdrs = ["fused_sdpa_cache_update_parser.h"],
    deps = [
        ":add_values_to_cache_parser",
        "//ml_drift_delegate/tflite:model_builder_helper",
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite/c:common",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
    ],
)

cc_library(
    name = "qsa_parser_utils",
    hdrs = ["qsa_parser_utils.h"],
    deps = [
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite/c:common",
        "//tflite/kernels:kernel_util",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:model",
    ],
)

cc_library(
    name = "qsa_indexer_update_parser",
    srcs = ["qsa_indexer_update_parser.cc"],
    hdrs = ["qsa_indexer_update_parser.h"],
    deps = [
        ":qsa_parser_utils",
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite/c:common",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:model",
    ],
)

cc_library(
    name = "sparse_sdpa_transposed_parser",
    srcs = ["sparse_sdpa_transposed_parser.cc"],
    hdrs = ["sparse_sdpa_transposed_parser.h"],
    deps = [
        ":add_values_to_cache_parser",
        ":qsa_parser_utils",
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite/c:common",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
    ],
)

cc_test(
    name = "sparse_sdpa_transposed_parser_test",
    srcs = ["sparse_sdpa_transposed_parser_test.cc"],
    deps = [
        ":add_values_to_cache_parser",
        ":sparse_sdpa_transposed_parser",
        "//ml_drift_delegate/tflite:object_reader",
        "//tflite:array",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//include/flatbuffers:flexbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:model",
    ],
)

cc_library(
    name = "qsa_indexer_update_kernel",
    srcs = ["qsa_indexer_update_kernel.cc"],
    hdrs = ["qsa_indexer_update_kernel.h"],
    deps = [
        ":qsa_indexer_update_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
    ],
)

cc_library(
    name = "sparse_sdpa_transposed_kernel",
    srcs = ["sparse_sdpa_transposed_kernel.cc"],
    hdrs = ["sparse_sdpa_transposed_kernel.h"],
    deps = [
        ":sparse_sdpa_transposed_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
    ],
)

cc_library(
    name = "fused_sdpa_cache_update_kernel",
    srcs = ["fused_sdpa_cache_update_kernel.cc"],
    hdrs = ["fused_sdpa_cache_update_kernel.h"],
    deps = [
        ":fused_sdpa_cache_update_parser",
        ":sdpa_transposed_kernel",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

mld_kernel_test(
    name = "fused_sdpa_cache_update_kernel_test",
    srcs = ["fused_sdpa_cache_update_kernel_test.cc"],
    platforms = [
        "opencl",
        "webgpu",
    ],
    deps = [
        ":add_values_to_cache_kernel",
        ":add_values_to_cache_parser",
        ":fused_sdpa_cache_update_kernel",
        ":fused_sdpa_cache_update_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
    ],
)

objc_library(
    name = "fused_sdpa_cache_update_kernel_test_objc_lib",
    testonly = True,
    srcs = [
        "fused_sdpa_cache_update_kernel_test.cc",
        "@ml_drift//ml_drift/common/kernels/tests:kernel_test.h",
        "@ml_drift//ml_drift/common/kernels/tests:metal_kernel_test.mm",
    ],
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":add_values_to_cache_kernel",
        ":add_values_to_cache_parser",
        ":fused_sdpa_cache_update_kernel",
        ":fused_sdpa_cache_update_parser",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
        "@ml_drift//ml_drift/metal/testing:test_util",
    ],
)

cc_test(
    name = "fused_sdpa_cache_update_kernel_test_mac",
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    deps = [
        ":fused_sdpa_cache_update_kernel_test_objc_lib",
    ],
)

mld_kernel_test(
    name = "qsa_composites_kernel_test",
    srcs = ["qsa_composites_kernel_test.cc"],
    platforms = [
        "opencl",
        "webgpu",
    ],
    deps = [
        ":add_values_to_cache_kernel",
        ":add_values_to_cache_parser",
        ":qsa_indexer_update_kernel",
        ":qsa_indexer_update_parser",
        ":sparse_sdpa_transposed_kernel",
        ":sparse_sdpa_transposed_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
        "@ml_drift//ml_drift/common/task:tuning_type",
    ],
)

objc_library(
    name = "qsa_composites_kernel_test_objc_lib",
    testonly = True,
    srcs = [
        "qsa_composites_kernel_test.cc",
        "@ml_drift//ml_drift/common/kernels/tests:kernel_test.h",
        "@ml_drift//ml_drift/common/kernels/tests:metal_kernel_test.mm",
    ],
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":add_values_to_cache_kernel",
        ":add_values_to_cache_parser",
        ":qsa_indexer_update_kernel",
        ":qsa_indexer_update_parser",
        ":sparse_sdpa_transposed_kernel",
        ":sparse_sdpa_transposed_parser",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
        "@ml_drift//ml_drift/common/task:tuning_type",
        "@ml_drift//ml_drift/metal/testing:test_util",
    ],
)

cc_test(
    name = "qsa_composites_kernel_test_mac",
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    deps = [
        ":qsa_composites_kernel_test_objc_lib",
    ],
)

cc_library(
    name = "block_ffw_parser",
    srcs = ["block_ffw_parser.cc"],
    hdrs = ["block_ffw_parser.h"],
    deps = [
        "//ml_drift_delegate/tflite:model_builder_helper",
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite:util",
        "//tflite/c:common",
        "//tflite/kernels:kernel_util",
        "//tflite/kernels/internal:tensor_utils_no_eigen",
        "@FP16",
        "@XNNPACK",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_test(
    name = "block_ffw_parser_test",
    srcs = ["block_ffw_parser_test.cc"],
    deps = [
        ":block_ffw_parser",
        ":custom_parsers",
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:shared_const_tensor_map",
        "//tflite/c:common",
        "@FP16",
        "@XNNPACK",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_library(
    name = "block_ffw_kernel",
    srcs = ["block_ffw_kernel.cc"],
    hdrs = ["block_ffw_kernel.h"],
    deps = [
        ":block_ffw_parser",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:flops_util",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:model_hints",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/kernels:fully_connected_util",
        "@ml_drift//ml_drift/common/task:buffer_desc",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
        "@ml_drift//ml_drift/common/task:util",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

mld_kernel_test(
    name = "block_ffw_kernel_test",
    srcs = ["block_ffw_kernel_test.cc"],
    platforms = [
        "opencl",
        "webgpu",
    ],
    deps = [
        ":block_ffw_kernel",
        ":block_ffw_parser",
        ":litert_op_selector",
        "//ml_drift_delegate/delegate/composite/ir:litert_op_selector",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
        "@ml_drift//ml_drift/common/task:weights_conversion",
        "@ml_drift//ml_drift/common/task:weights_layout",
        "@ml_drift//ml_drift/common/transformations/ir:transform",
    ],
)

objc_library(
    name = "block_ffw_kernel_test_objc_lib",
    testonly = True,
    srcs = [
        "block_ffw_kernel_test.cc",
        "@ml_drift//ml_drift/common/kernels/tests:kernel_test.h",
        "@ml_drift//ml_drift/common/kernels/tests:metal_kernel_test.mm",
    ],
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":block_ffw_kernel",
        ":block_ffw_parser",
        ":litert_op_selector",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
        "@ml_drift//ml_drift/common/task:weights_conversion",
        "@ml_drift//ml_drift/common/task:weights_layout",
        "@ml_drift//ml_drift/common/transformations/ir:transform",
        "@ml_drift//ml_drift/metal/testing:test_util",
        "//ml_drift_delegate/delegate/composite/ir:litert_op_selector",
    ],
)

cc_test(
    name = "block_ffw_kernel_test_mac",
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    deps = [
        ":block_ffw_kernel_test_objc_lib",
    ],
)

cc_library(
    name = "rotated_linear_parser",
    srcs = ["rotated_linear_parser.cc"],
    hdrs = ["rotated_linear_parser.h"],
    deps = [
        ":kronecker_rotation_kernel",
        "//ml_drift_delegate/tflite:model_builder_helper",
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:operation_parser",
        "//tflite:builtin_ops",
        "//tflite:framework",
        "//tflite:util",
        "//tflite/c:common",
        "//tflite/kernels:kernel_util",
        "//tflite/kernels/internal:tensor_utils_no_eigen",
        "@FP16",
        "@XNNPACK",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_test(
    name = "rotated_linear_parser_test",
    srcs = ["rotated_linear_parser_test.cc"],
    deps = [
        ":custom_parsers",
        ":kronecker_rotation_kernel",
        ":rotated_linear_parser",
        "//ml_drift_delegate/delegate/composite/ir:custom_parsers",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:shared_const_tensor_map",
        "//tflite:builtin_ops",
        "//tflite:framework",
        "//tflite:framework_stable",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_library(
    name = "custom_parsers",
    srcs = ["custom_parsers.cc"],
    hdrs = [
        "custom_parsers.h",
        "//ml_drift_delegate/tflite:custom_parsers.h",
    ],
    deps = [
        ":add_values_to_cache_parser",
        ":block_ffw_parser",
        ":fused_sdpa_cache_update_parser",
        ":gated_delta_update_parser",
        ":glu_parser",
        ":l2_clip_parser",
        ":moe_experts_parser",
        ":qkv_norm_rope_parser",
        ":qsa_indexer_update_parser",
        ":rope_parser",
        ":rotated_linear_parser",
        ":runtime_batched_matmul_parser",
        ":sdpa_transposed_parser",
        ":short_conv_step_parser",
        ":sparse_sdpa_transposed_parser",
        "//ml_drift_delegate/tflite:operation_parser",
        "//ml_drift_delegate/tflite:unimplemented_operation_parser",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:gpu_info",
    ],
)

mld_kernel_test(
    name = "add_values_to_cache_kernel_test",
    srcs = ["add_values_to_cache_kernel_test.cc"],
    platforms = [
        "opencl",
        "webgpu",
    ],
    deps = [
        ":add_values_to_cache_kernel",
        ":add_values_to_cache_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
    ],
)

mld_kernel_test(
    name = "l2_clip_kernel_test",
    srcs = ["l2_clip_kernel_test.cc"],
    platforms = [
        "opencl",
        "webgpu",
    ],
    deps = [
        ":l2_clip_kernel",
        ":l2_clip_parser",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
    ],
)

mld_kernel_test(
    name = "short_conv_step_kernel_test",
    srcs = ["short_conv_step_kernel_test.cc"],
    platforms = [
        "opencl",
        "webgpu",
    ],
    deps = [
        ":short_conv_step_kernel",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
    ],
)

mld_kernel_test(
    name = "kronecker_rotation_kernel_test",
    srcs = ["kronecker_rotation_kernel_test.cc"],
    platforms = [
        "opencl",
        "webgpu",
    ],
    deps = [
        ":kronecker_rotation_kernel",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
        "@ml_drift//ml_drift/common/task:tuning_type",
    ],
)

# The Mac test targets are defined separately from mld_kernel_test to tag the
# objc_library and cc_test with "manual", "notap", and "nobuilder". This prevents
# non-Apple presubmits (TAP on Linux) from failing during target analysis due to
# objc_library not being supported on non-Apple platforms, while still allowing
# explicit test execution with:
# bazel test -c opt --config=darwin_arm64 //third_party/odml/litert/ml_drift/delegate/composite:short_conv_step_kernel_test_mac
objc_library(
    name = "short_conv_step_kernel_test_objc_lib",
    testonly = True,
    srcs = [
        "short_conv_step_kernel_test.cc",
        "@ml_drift//ml_drift/common/kernels/tests:kernel_test.h",
        "@ml_drift//ml_drift/common/kernels/tests:metal_kernel_test.mm",
    ],
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":short_conv_step_kernel",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:testing_util",
        "@ml_drift//ml_drift/metal/testing:test_util",
    ],
)

cc_test(
    name = "short_conv_step_kernel_test_mac",
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    deps = [
        ":short_conv_step_kernel_test_objc_lib",
    ],
)

cc_library(
    name = "symmetric_quantized_fully_connected",
    srcs = ["symmetric_quantized_fully_connected.cc"],
    hdrs = ["symmetric_quantized_fully_connected.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings:string_view",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:model_hints",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_test(
    name = "symmetric_quantized_fully_connected_test",
    srcs = ["symmetric_quantized_fully_connected_test.cc"],
    deps = [
        ":symmetric_quantized_fully_connected",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_library(
    name = "litert_op_selector",
    srcs = ["litert_op_selector.cc"],
    hdrs = ["litert_op_selector.h"],
    deps = [
        ":add_values_to_cache_kernel",
        ":add_values_to_cache_parser",
        ":block_ffw_kernel",
        ":block_ffw_parser",
        ":decode_reshapes",
        ":fp32_sin_cos_kernel",
        ":fused_sdpa_cache_update_kernel",
        ":fused_sdpa_cache_update_parser",
        ":gated_delta_update_kernel",
        ":gated_delta_update_parser",
        ":glu_kernel",
        ":glu_parser",
        ":kronecker_rotation_kernel",
        ":l2_clip_kernel",
        ":l2_clip_parser",
        ":moe_experts_kernel",
        ":moe_experts_parser",
        ":qkv_norm_rope_kernel",
        ":qkv_norm_rope_parser",
        ":qsa_indexer_update_kernel",
        ":qsa_indexer_update_parser",
        ":router_topk",
        ":runtime_batched_matmul_kernel",
        ":runtime_batched_matmul_parser",
        ":sdpa_kernel",
        ":sdpa_transposed_kernel",
        ":sdpa_transposed_parser",
        ":short_conv_step_kernel",
        ":short_conv_step_parser",
        ":sparse_sdpa_transposed_kernel",
        ":sparse_sdpa_transposed_parser",
        ":symmetric_quantized_fully_connected",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:gpu_model_util",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common/selectors:operation_selector",
        "@ml_drift//ml_drift/common/selectors:special_selector",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_test(
    name = "litert_op_selector_test",
    srcs = ["litert_op_selector_test.cc"],
    deps = [
        ":add_values_to_cache_parser",
        ":block_ffw_parser",
        ":fused_sdpa_cache_update_parser",
        ":kronecker_rotation_kernel",
        ":litert_op_selector",
        ":sdpa_transposed_parser",
        ":short_conv_step_parser",
        ":sparse_sdpa_transposed_parser",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:tensor_handle",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)
