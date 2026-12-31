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
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "ml_drift_tuning_config",
    srcs = ["ml_drift_tuning_config.cc"],
    hdrs = ["ml_drift_tuning_config.h"],
    deps = [
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/hash",
    ],
)

cc_test(
    name = "ml_drift_tuning_config_test",
    srcs = ["ml_drift_tuning_config_test.cc"],
    deps = [
        ":ml_drift_tuning_config",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "ml_drift_buffer",
    srcs = ["ml_drift_buffer.cc"],
    hdrs = ["ml_drift_buffer.h"],
    deps = [
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/internal:type_id",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/cl:cl_command_queue",
        "@ml_drift//ml_drift/cl:cl_context",
        "@ml_drift//ml_drift/cl:cl_memory",
        "@ml_drift//ml_drift/cl:inference_context",
        "@ml_drift//ml_drift/cl:opencl_wrapper",
        "@ml_drift//ml_drift/cl:tensor",
        "@ml_drift//ml_drift/cl:util",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@opencl_headers",
    ],
)

cc_library(
    name = "hoisted_quantized_fc",
    srcs = ["hoisted_quantized_fc.cc"],
    hdrs = ["hoisted_quantized_fc.h"],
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
        "@ml_drift//ml_drift/common/kernels:fully_connected_util",
        "@ml_drift//ml_drift/common/task:compiler_options",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_library(
    name = "metal_decode_quantized_fc",
    srcs = ["metal_decode_quantized_fc.cc"],
    hdrs = ["metal_decode_quantized_fc.h"],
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
        "@ml_drift//ml_drift/common/task:buffer_desc",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
        "@ml_drift//ml_drift/common/task:util",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_library(
    name = "prefill_tiled_quantized_fc",
    srcs = ["prefill_tiled_quantized_fc.cc"],
    hdrs = ["prefill_tiled_quantized_fc.h"],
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
        "@ml_drift//ml_drift/common/kernels:fully_connected_util",
        "@ml_drift//ml_drift/common/task:compiler_options",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
        "@ml_drift//ml_drift/common/task:util",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_test(
    name = "prefill_tiled_quantized_fc_test",
    srcs = ["prefill_tiled_quantized_fc_test.cc"],
    # gpu_model_builder.h includes ml_drift/common/op_attrs.h which fails under
    # the OSS Linux libstdc++ 8 sysroot (matches ml_drift_helpers_test).
    tags = ["no_oss"],
    deps = [
        ":prefill_tiled_quantized_fc",
        "//tensor/utils:matchers",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_library(
    name = "arithmetic_ml_drift",
    srcs = ["arithmetic_ml_drift.cc"],
    hdrs = ["arithmetic_ml_drift.h"],
    deps = [
        ":hoisted_quantized_fc",
        ":metal_decode_quantized_fc",
        ":ml_drift_helpers",
        ":prefill_tiled_quantized_fc",
        "//ml_drift_delegate/delegate/composite:tiled_quantized_fully_connected_kernel",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:arithmetic_graph",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/internal:graph",
        "//tensor/internal:mixin",
        "//tensor/internal:type_id",
        "//tensor/utils:macros",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:model_hints",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/kernels:conv_wave_matrix_apple",
        "@ml_drift//ml_drift/common/kernels:elementwise",
        "@ml_drift//ml_drift/common/kernels:embedding_lookup",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/kernels:one_hot",
        "@ml_drift//ml_drift/common/kernels:prelu",
        "@ml_drift//ml_drift/common/kernels:quantize_and_dequantize",
        "@ml_drift//ml_drift/common/kernels:reduce",
        "@ml_drift//ml_drift/common/selectors:convolution_selector",
        "@ml_drift//ml_drift/common/selectors:simple_selectors",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_library(
    name = "trace_ml_drift_runner",
    hdrs = ["trace_ml_drift_runner.h"],
    deps = [
        ":arithmetic_ml_drift",
        ":ml_drift_buffer",
        ":ml_drift_conversion",
        "//tensor",
        "//tensor:buffer",
        "//tensor/internal:graph",
        "//tensor/runners/ml_drift:ml_drift_cl_model_runner",
        "//tensor/runners/ml_drift:ml_drift_model_runner_base",
        "//tensor/utils:macros",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:util",
    ],
)

cc_library(
    name = "ml_drift_conversion",
    srcs = ["ml_drift_conversion.cc"],
    hdrs = ["ml_drift_conversion.h"],
    deps = [
        ":arithmetic_ml_drift",
        ":ml_drift_helpers",
        "//tensor",
        "//tensor/internal:graph",
        "//tensor/utils:macros",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:gpu_model_builder",
    ],
)

cc_test(
    name = "ml_drift_conversion_test",
    srcs = ["ml_drift_conversion_test.cc"],
    tags = [
        "noasan",
        "requires-gpu-sm90",  # OpenCL/MIG-compatible
    ],
    deps = [
        ":arithmetic_ml_drift",
        ":ml_drift_buffer",
        ":ml_drift_conversion",
        ":ml_drift_helpers",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/internal:graph",
        "//tensor/runners/ml_drift:ml_drift_dummy_weight_creator",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/cl:cl_test",
        "@ml_drift//ml_drift/cl:inference_context",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:model_hints",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/selectors:convolution_selector",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:weights_conversion",
    ],
)

cc_test(
    name = "ml_drift_conversion_numerical_test",
    srcs = ["ml_drift_conversion_numerical_test.cc"],
    tags = [
        "noasan",
        "requires-gpu-sm90",  # OpenCL/MIG-compatible
    ],
    deps = [
        ":arithmetic_ml_drift",
        ":metal_decode_quantized_fc",
        ":ml_drift_buffer",
        ":ml_drift_conversion",
        ":ml_drift_helpers",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/testing:numerical_test_suite",
        "//tensor/internal:graph",
        "//tensor/internal:graph_traversal",
        "//tensor/internal:type_id",
        "//tensor/runners/ml_drift:ml_drift_dummy_weight_creator",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:any",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/cl:cl_command_queue",
        "@ml_drift//ml_drift/cl:environment",
        "@ml_drift//ml_drift/cl:inference_context",
        "@ml_drift//ml_drift/cl:opencl_wrapper",
        "@ml_drift//ml_drift/cl:tensor",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:model_hints",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/task:compiler_options",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_test(
    name = "trace_ml_drift_runner_test",
    srcs = ["trace_ml_drift_runner_test.cc"],
    tags = [
        "noasan",
        "requires-gpu-sm90",  # OpenCL/MIG-compatible
    ],
    deps = [
        ":arithmetic_ml_drift",
        ":trace_ml_drift_runner",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/internal:compile",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:precision",
    ],
)

cc_library(
    name = "ml_drift_helpers",
    srcs = ["ml_drift_helpers.cc"],
    hdrs = ["ml_drift_helpers.h"],
    deps = [
        ":ml_drift_buffer",
        "//tensor:datatypes",
        "//tensor/internal:graph",
        "//tensor/utils:macros",
        "//tensor/utils:parallel",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/hash",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model_hints",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_test(
    name = "ml_drift_helpers_test",
    srcs = ["ml_drift_helpers_test.cc"],
    # ml_drift/common/op_attrs.h fails to compile under OSS Linux's libstdc++ 8 sysroot.
    tags = ["no_oss"],
    deps = [
        ":ml_drift_helpers",
        "//tensor/internal:graph",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:shape",
    ],
)
