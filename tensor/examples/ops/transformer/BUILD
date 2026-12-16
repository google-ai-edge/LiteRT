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

load("@rules_cc//cc:cc_library.bzl", "cc_library")
# copybara:uncomment load("@rules_cc//cc:cc_test.bzl", "cc_test")

# Basic build rules for the transformer ops library.
package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "transformer_ops",
    hdrs = ["transformer_ops.h"],
    deps = [
        ":transformer_ops_graph",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/internal:arithmetic_helpers",
        "//tensor/internal:graph",
        "//tensor/internal:mixin",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:source_location",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "transformer_block",
    hdrs = ["transformer_block.h"],
    deps = [
        ":transformer_ops",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/internal:arithmetic_helpers",
        "//tensor/internal:graph",
        "//tensor/utils:macros",
        "@com_google_absl//absl/meta:type_traits",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "transformer_ops_graph",
    hdrs = ["transformer_ops_graph.h"],
    deps = [
        "//tensor/internal:graph",
        "//tensor/internal:mixin",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "transformer_ops_common",
    srcs = ["transformer_ops_common.cc"],
    hdrs = ["transformer_ops_common.h"],
    deps = [
        ":transformer_ops_graph",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/internal:arithmetic_helpers",
        "//tensor/internal:graph",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "transformer_ops_nnpack",
    srcs = ["transformer_ops_nnpack.cc"],
    hdrs = ["transformer_ops_nnpack.h"],
    deps = [
        ":transformer_ops_common",
        ":transformer_ops_graph",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/common_nnpack:conversion",
        "//tensor/internal:graph",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

# copybara:uncomment_begin(google-only)
#
# cc_library(
#     name = "transformer_ops_execution_plan",
#     srcs = ["transformer_ops_execution_plan.cc"],
#     hdrs = ["transformer_ops_execution_plan.h"],
#     deps = [
#         ":transformer_ops_graph",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/strings:string_view",
#         "//tensor",
#         "//tensor:arithmetic_graph",
#         "//tensor/backends/execution_plan:arithmetic_execution_plan",
#         "//tensor/backends/execution_plan:execution_plan_conversion",
#         "//tensor/internal:graph",
#         "//tensor/internal:graph_traversal",
#         "//tensor/internal:mixin",
#         "//tensor/utils:macros",
#     ],
# )
#
# cc_library(
#     name = "transformer_ops_ml_drift",
#     srcs = ["transformer_ops_ml_drift.cc"],
#     hdrs = ["transformer_ops_ml_drift.h"],
#     deps = [
#         ":transformer_ops_common",
#         ":transformer_ops_graph",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/strings:str_format",
#         "@com_google_absl//absl/strings:string_view",
#         "@ml_drift//ml_drift/common:data_type",
#         "@ml_drift//ml_drift/common:gpu_info",
#         "@ml_drift//ml_drift/common:gpu_model_builder",
#         "@ml_drift//ml_drift/common:kernel_info",
#         "@ml_drift//ml_drift/common:operations",
#         "@ml_drift//ml_drift/common:shape",
#         "@ml_drift//ml_drift/common:tensor",
#         "@ml_drift//ml_drift/common:types",
#         "@ml_drift//ml_drift/common/task:buffer_desc",
#         "@ml_drift//ml_drift/common/task:gpu_object_desc",
#         "@ml_drift//ml_drift/common/task:gpu_operation",
#         "@ml_drift//ml_drift/common/task:gpu_tensor",
#         "@ml_drift//ml_drift/common/task:tensor_desc",
#         "@ml_drift//ml_drift/common/task:tuning_type",
#         "//ml_drift_delegate/delegate/composite:add_values_to_cache_kernel",
#         "//ml_drift_delegate/delegate/composite:add_values_to_cache_parser",
#         "//tensor:buffer",
#         "//tensor:datatypes",
#         "//tensor/backends/ml_drift:arithmetic_ml_drift",
#         "//tensor/backends/ml_drift:ml_drift_helpers",
#         "//tensor/internal:graph",
#         "//tensor/internal:mixin",
#         "//tensor/utils:macros",
#     ],
# )
# copybara:uncomment_end

cc_library(
    name = "transformer_ops_tflite",
    hdrs = ["transformer_ops_tflite.h"],
    deps = [
        ":transformer_ops_common",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/backends/tflite:arithmetic_tflite",
        "//tensor/internal:arithmetic_helpers",
        "//tensor/utils:macros",
    ],
)

cc_library(
    name = "transformer_ops_xnnpack",
    srcs = ["transformer_ops_xnnpack.cc"],
    hdrs = ["transformer_ops_xnnpack.h"],
    deps = [
        ":transformer_ops_graph",
        ":transformer_ops_nnpack",
        "//tensor/backends/xnnpack:arithmetic",
        "//tensor/backends/xnnpack:conversion",
        "//tensor/internal:graph",
        "//tensor/internal:mixin",
        "@com_google_absl//absl/status",
    ],
)

cc_library(
    name = "transformer_ops_ynnpack",
    srcs = ["transformer_ops_ynnpack.cc"],
    hdrs = ["transformer_ops_ynnpack.h"],
    deps = [
        ":transformer_ops_graph",
        ":transformer_ops_nnpack",
        "//tensor/backends/ynnpack:arithmetic",
        "//tensor/backends/ynnpack:conversion",
        "//tensor/internal:graph",
        "//tensor/internal:mixin",
        "@com_google_absl//absl/status",
    ],
)

# copybara:uncomment_begin(google-only)
# cc_test(
#     name = "transformer_ops_numerical_test",
#     srcs = ["transformer_ops_numerical_test.cc"],
#     tags = [
#         "requires-gpu-sm90",  # OpenCL/MIG-compatible
#     ],
#     deps = [
#         ":transformer_ops",
#         ":transformer_ops_graph",
#         ":transformer_ops_ml_drift",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/container:flat_hash_map",
#         "@com_google_absl//absl/log:absl_log",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:status_matchers",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/types:source_location",
#         "@com_google_absl//absl/types:span",
#         "@ml_drift//ml_drift/cl:environment",
#         "@ml_drift//ml_drift/cl:inference_context",
#         "@ml_drift//ml_drift/cl:opencl_wrapper",
#         "@ml_drift//ml_drift/common:data_type",
#         "@ml_drift//ml_drift/common:gpu_info",
#         "@ml_drift//ml_drift/common:gpu_model",
#         "@ml_drift//ml_drift/common:gpu_model_builder",
#         "@ml_drift//ml_drift/common:model",
#         "@ml_drift//ml_drift/common:operations",
#         "@ml_drift//ml_drift/common:precision",
#         "@ml_drift//ml_drift/common:shape",
#         "@ml_drift//ml_drift/common:tensor",
#         "@ml_drift//ml_drift/common/task:tensor_desc",
#         "//tensor",
#         "//tensor:arithmetic",
#         "//tensor:datatypes",
#         "//tensor/backends/ml_drift:arithmetic_ml_drift",
#         "//tensor/backends/ml_drift:ml_drift_conversion",
#         "//tensor/backends/ml_drift:ml_drift_helpers",
#         "//tensor/backends/tflite:arithmetic_tflite",
#         "//tensor/backends/tflite:tflite_flatbuffer_conversion",
#         "//tensor/internal:arithmetic_helpers",
#         "//tensor/internal:graph",
#         "//tensor/internal:mixin",
#         "//tensor/parsers/tflite:tflite_flatbuffer_parser",
#         "//tensor/runners/ml_drift:ml_drift_dummy_weight_creator",
#         "//tensor/utils:macros",
#         "//tensor/utils:matchers",
#     ],
# )
#
# cc_test(
#     name = "transformer_ops_tflite_test",
#     srcs = ["transformer_ops_tflite_test.cc"],
#     deps = [
#         ":transformer_ops",
#         ":transformer_ops_tflite",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/types:span",
#         "//tensor",
#         "//tensor:datatypes",
#         "//tensor/backends/tflite:arithmetic_tflite",
#         "//tensor/backends/tflite:tflite_flatbuffer_conversion",
#         "//tensor/utils:matchers",
#         "//tflite:framework",
#         "//tflite/c:c_api_types",
#         "//tflite/core:framework",
#         "//tflite/core/kernels:builtin_ops",
#     ],
# )
#
# cc_test(
#     name = "transformer_ops_test",
#     srcs = ["transformer_ops_test.cc"],
#     deps = [
#         ":transformer_block",
#         ":transformer_ops",
#         ":transformer_ops_graph",
#         ":transformer_ops_xnnpack",
#         ":transformer_ops_ynnpack",
#         "@com_google_googletest//:gtest_main",
#         "@XNNPACK",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:status_matchers",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/types:span",
#         "//tensor",
#         "//tensor:arithmetic",
#         "//tensor:buffer",
#         "//tensor:datatypes",
#         "//tensor/backends/common_nnpack:conversion",
#         "//tensor/backends/xnnpack:arithmetic",
#         "//tensor/backends/xnnpack:conversion",
#         "//tensor/backends/xnnpack:graph",
#         "//tensor/backends/ynnpack:arithmetic",
#         "//tensor/internal:graph",
#         "//tensor/internal:mixin",
#         "//tensor/runners/xnnpack:runner",
#         "//tensor/runners/ynnpack:runner",
#         "//tensor/utils:macros",
#         "//tensor/utils:matchers",
#     ],
# )
#
# copybara:uncomment_end
