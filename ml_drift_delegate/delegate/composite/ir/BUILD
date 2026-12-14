# Copyright 2026 Google LLC.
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

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = [
        "//third_party/odml/infra/ml_drift_delegate:__subpackages__",
        "//ml_drift_delegate/delegate:__subpackages__",
        # copybara:uncomment "//third_party/py/ai_edge_jax/generative/backends/cpu_gpu/compat:__subpackages__",
    ],
)

cc_library(
    name = "add_values_to_cache_parser",
    srcs = ["add_values_to_cache_parser.cc"],
    hdrs = ["add_values_to_cache_parser.h"],
    deps = [
        "//ml_drift_delegate/delegate/composite:add_values_to_cache_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//tflite/c:common",
        "//tflite/kernels:kernel_util",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)

cc_library(
    name = "moe_experts_parser",
    srcs = ["moe_experts_parser.cc"],
    hdrs = ["moe_experts_parser.h"],
    deps = [
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//ml_drift_delegate/tflite:model_builder_helper",
        "//ml_drift_delegate/tflite/convert:convert_aux",
        "//tflite:builtin_ops",
        "//tflite/c:common",
        "//tflite/kernels:kernel_util",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_library(
    name = "runtime_batched_matmul_parser",
    srcs = ["runtime_batched_matmul_parser.cc"],
    hdrs = ["runtime_batched_matmul_parser.h"],
    deps = [
        "//ml_drift_delegate/delegate/composite:add_values_to_cache_parser",
        "//ml_drift_delegate/delegate/composite:runtime_batched_matmul_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//ml_drift_delegate/tflite:model_builder_helper",
        "//tflite/c:common",
        "//tflite/kernels:kernel_util",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_library(
    name = "sdpa_transposed_parser",
    srcs = ["sdpa_transposed_parser.cc"],
    hdrs = ["sdpa_transposed_parser.h"],
    deps = [
        "//ml_drift_delegate/delegate/composite:add_values_to_cache_parser",
        "//ml_drift_delegate/delegate/composite:sdpa_transposed_parser",
        "//ml_drift_delegate/delegate/composite:sdpa_transposed_support",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//tflite/c:common",
        "//tflite/kernels:kernel_util",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/kernels:fully_connected",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_library(
    name = "glu_parser",
    srcs = ["glu_parser.cc"],
    hdrs = ["glu_parser.h"],
    deps = [
        "//ml_drift_delegate/delegate/composite:glu_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//tflite/c:common",
        "//tflite/kernels:kernel_util",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)

cc_library(
    name = "qkv_norm_rope_parser",
    srcs = ["qkv_norm_rope_parser.cc"],
    hdrs = ["qkv_norm_rope_parser.h"],
    deps = [
        "//ml_drift_delegate/delegate/composite:qkv_norm_rope_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//ml_drift_delegate/tflite/convert:convert_aux",
        "//tflite/c:common",
        "//tflite/kernels:kernel_util",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)

cc_library(
    name = "l2_clip_parser",
    srcs = ["l2_clip_parser.cc"],
    hdrs = ["l2_clip_parser.h"],
    deps = [
        "//ml_drift_delegate/delegate/composite:l2_clip_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//ml_drift_delegate/tflite/convert:convert_aux",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)

cc_library(
    name = "short_conv_step_parser",
    srcs = ["short_conv_step_parser.cc"],
    hdrs = ["short_conv_step_parser.h"],
    deps = [
        "//ml_drift_delegate/delegate/composite:short_conv_step_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)

cc_library(
    name = "rope_parser",
    srcs = ["rope_parser.cc"],
    hdrs = ["rope_parser.h"],
    deps = [
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//ml_drift_delegate/tflite/convert:convert_aux",
        "//ml_drift_delegate/tflite/support:support_rotary_positional_embedding",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:operations",
    ],
)

cc_library(
    name = "gated_delta_update_parser",
    srcs = ["gated_delta_update_parser.cc"],
    hdrs = ["gated_delta_update_parser.h"],
    deps = [
        "//ml_drift_delegate/delegate/composite:gated_delta_update_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)

cc_library(
    name = "fused_sdpa_cache_update_parser",
    srcs = ["fused_sdpa_cache_update_parser.cc"],
    hdrs = ["fused_sdpa_cache_update_parser.h"],
    deps = [
        "//ml_drift_delegate/delegate/composite:add_values_to_cache_parser",
        "//ml_drift_delegate/delegate/composite:fused_sdpa_cache_update_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)

cc_library(
    name = "qsa_indexer_update_parser",
    srcs = ["qsa_indexer_update_parser.cc"],
    hdrs = ["qsa_indexer_update_parser.h"],
    deps = [
        "//ml_drift_delegate/delegate/composite:qsa_indexer_update_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//ml_drift_delegate/tflite/convert:convert_aux",
        "//tflite/c:common",
        "//tflite/kernels:kernel_util",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)

cc_library(
    name = "sparse_sdpa_transposed_parser",
    srcs = ["sparse_sdpa_transposed_parser.cc"],
    hdrs = ["sparse_sdpa_transposed_parser.h"],
    deps = [
        "//ml_drift_delegate/delegate/composite:add_values_to_cache_parser",
        "//ml_drift_delegate/delegate/composite:sparse_sdpa_transposed_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//ml_drift_delegate/tflite/convert:convert_aux",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)

cc_library(
    name = "block_ffw_parser",
    srcs = ["block_ffw_parser.cc"],
    hdrs = ["block_ffw_parser.h"],
    deps = [
        "//ml_drift_delegate/delegate/composite:block_ffw_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//tflite/c:common",
        "@XNNPACK",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_library(
    name = "rotated_linear_parser",
    srcs = ["rotated_linear_parser.cc"],
    hdrs = ["rotated_linear_parser.h"],
    deps = [
        "//ml_drift_delegate/delegate/composite:kronecker_rotation_kernel",
        "//ml_drift_delegate/delegate/composite:rotated_linear_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//tflite/c:common",
        "@XNNPACK",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
    ],
)

cc_library(
    name = "custom_parsers",
    srcs = ["custom_parsers.cc"],
    hdrs = ["custom_parsers.h"],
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
        "//ml_drift_delegate/delegate/composite:block_ffw_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
    ],
)

cc_library(
    name = "litert_op_selector",
    srcs = ["litert_op_selector.cc"],
    hdrs = ["litert_op_selector.h"],
    deps = [
        "//ml_drift_delegate/delegate:ml_drift_custom_op_registry_bridge",
        "//ml_drift_delegate/delegate/composite:add_values_to_cache_kernel",
        "//ml_drift_delegate/delegate/composite:block_ffw_kernel",
        "//ml_drift_delegate/delegate/composite:block_ffw_parser",
        "//ml_drift_delegate/delegate/composite:fp32_sin_cos_kernel",
        "//ml_drift_delegate/delegate/composite:fused_sdpa_cache_update_kernel",
        "//ml_drift_delegate/delegate/composite:gated_delta_update_kernel",
        "//ml_drift_delegate/delegate/composite:glu_kernel",
        "//ml_drift_delegate/delegate/composite:kronecker_rotation_kernel",
        "//ml_drift_delegate/delegate/composite:l2_clip_kernel",
        "//ml_drift_delegate/delegate/composite:moe_experts_kernel",
        "//ml_drift_delegate/delegate/composite:qkv_norm_rope_kernel",
        "//ml_drift_delegate/delegate/composite:qsa_indexer_update_kernel",
        "//ml_drift_delegate/delegate/composite:qsa_indexer_update_parser",
        "//ml_drift_delegate/delegate/composite:runtime_batched_matmul_kernel",
        "//ml_drift_delegate/delegate/composite:sdpa_kernel",
        "//ml_drift_delegate/delegate/composite:sdpa_transposed_kernel",
        "//ml_drift_delegate/delegate/composite:short_conv_step_kernel",
        "//ml_drift_delegate/delegate/composite:sparse_sdpa_transposed_kernel",
        "//ml_drift_delegate/delegate/composite:sparse_sdpa_transposed_parser",
        "//ml_drift_delegate/delegate/composite:symmetric_quantized_fully_connected",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:ir_model_util",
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
        ":litert_op_selector",
        "//ml_drift_delegate/delegate/composite:add_values_to_cache_parser",
        "//ml_drift_delegate/delegate/composite:block_ffw_parser",
        "//ml_drift_delegate/delegate/composite:kronecker_rotation_kernel",
        "//ml_drift_delegate/delegate/composite:qsa_indexer_update_parser",
        "//ml_drift_delegate/delegate/composite:sdpa_transposed_parser",
        "//ml_drift_delegate/delegate/composite:short_conv_step_parser",
        "//ml_drift_delegate/delegate/composite:sparse_sdpa_transposed_parser",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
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
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_test(
    name = "add_values_to_cache_parser_test",
    srcs = ["add_values_to_cache_parser_test.cc"],
    deps = [
        ":add_values_to_cache_parser",
        "//ml_drift_delegate/delegate/composite:add_values_to_cache_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite/convert:convert_testing_utils",
        "//ml_drift_delegate/tflite/convert:stub_delegate",
        "//tflite:builtin_ops",
        "//tflite:framework_stable",
        "//tflite/c:common",
        "//tflite/core/c:private_common",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:shape",
    ],
)

cc_test(
    name = "moe_experts_parser_test",
    srcs = ["moe_experts_parser_test.cc"],
    deps = [
        ":moe_experts_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//ml_drift_delegate/tflite:shared_const_tensor_map",
        "//ml_drift_delegate/tflite/convert:convert_testing_utils",
        "//ml_drift_delegate/tflite/convert:stub_delegate",
        "//tflite:builtin_ops",
        "//tflite:framework_stable",
        "//tflite/c:common",
        "//tflite/core/c:private_common",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:operations",
    ],
)

cc_test(
    name = "runtime_batched_matmul_parser_test",
    srcs = ["runtime_batched_matmul_parser_test.cc"],
    deps = [
        ":runtime_batched_matmul_parser",
        "//ml_drift_delegate/delegate/composite:runtime_batched_matmul_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite/convert:convert_testing_utils",
        "//ml_drift_delegate/tflite/convert:stub_delegate",
        "//tflite:builtin_ops",
        "//tflite:framework_stable",
        "//tflite/c:common",
        "//tflite/core/c:private_common",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)

cc_test(
    name = "sdpa_transposed_parser_test",
    srcs = ["sdpa_transposed_parser_test.cc"],
    deps = [
        ":sdpa_transposed_parser",
        "//ml_drift_delegate/delegate/composite:sdpa_transposed_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//ml_drift_delegate/tflite/convert:convert_testing_utils",
        "//ml_drift_delegate/tflite/convert:stub_delegate",
        "//tflite:builtin_ops",
        "//tflite:framework_stable",
        "//tflite/c:common",
        "//tflite/core/c:private_common",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_test(
    name = "rope_parser_test",
    srcs = ["rope_parser_test.cc"],
    deps = [
        ":rope_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite/convert:convert_testing_utils",
        "//ml_drift_delegate/tflite/convert:stub_delegate",
        "//tflite:builtin_ops",
        "//tflite:framework_stable",
        "//tflite/c:common",
        "//tflite/core/c:private_common",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:operations",
    ],
)

cc_test(
    name = "glu_parser_test",
    srcs = ["glu_parser_test.cc"],
    deps = [
        ":glu_parser",
        "//ml_drift_delegate/delegate/composite:glu_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite/convert:convert_testing_utils",
        "//ml_drift_delegate/tflite/convert:stub_delegate",
        "//tflite:builtin_ops",
        "//tflite:framework_stable",
        "//tflite/c:common",
        "//tflite/core/c:private_common",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)

cc_test(
    name = "qkv_norm_rope_parser_test",
    srcs = ["qkv_norm_rope_parser_test.cc"],
    deps = [
        ":qkv_norm_rope_parser",
        "//ml_drift_delegate/delegate/composite:qkv_norm_rope_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite/convert:convert_testing_utils",
        "//ml_drift_delegate/tflite/convert:stub_delegate",
        "//tflite:builtin_ops",
        "//tflite:framework_stable",
        "//tflite/c:common",
        "//tflite/core/c:private_common",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:operations",
    ],
)

cc_test(
    name = "gated_delta_update_parser_test",
    srcs = ["gated_delta_update_parser_test.cc"],
    deps = [
        ":gated_delta_update_parser",
        "//ml_drift_delegate/delegate/composite:gated_delta_update_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite/convert:convert_testing_utils",
        "//ml_drift_delegate/tflite/convert:stub_delegate",
        "//tflite:builtin_ops",
        "//tflite:framework_stable",
        "//tflite/c:common",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)

cc_test(
    name = "l2_clip_parser_test",
    srcs = ["l2_clip_parser_test.cc"],
    deps = [
        ":l2_clip_parser",
        "//ml_drift_delegate/delegate/composite:l2_clip_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite/convert:convert_testing_utils",
        "//ml_drift_delegate/tflite/convert:stub_delegate",
        "//tflite:builtin_ops",
        "//tflite:framework_stable",
        "//tflite/c:common",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)

cc_test(
    name = "short_conv_step_parser_test",
    srcs = ["short_conv_step_parser_test.cc"],
    deps = [
        ":short_conv_step_parser",
        "//ml_drift_delegate/delegate/composite:short_conv_step_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite/convert:convert_testing_utils",
        "//ml_drift_delegate/tflite/convert:stub_delegate",
        "//tflite:builtin_ops",
        "//tflite:framework_stable",
        "//tflite/c:common",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)

cc_test(
    name = "fused_sdpa_cache_update_parser_test",
    srcs = ["fused_sdpa_cache_update_parser_test.cc"],
    deps = [
        ":fused_sdpa_cache_update_parser",
        "//ml_drift_delegate/delegate/composite:fused_sdpa_cache_update_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite/convert:convert_testing_utils",
        "//ml_drift_delegate/tflite/convert:stub_delegate",
        "//tflite:builtin_ops",
        "//tflite:framework_stable",
        "//tflite/c:common",
        "//tflite/core/c:private_common",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:shape",
    ],
)

cc_test(
    name = "block_ffw_parser_test",
    srcs = ["block_ffw_parser_test.cc"],
    deps = [
        ":block_ffw_parser",
        ":custom_parsers",
        "//ml_drift_delegate/delegate/composite:block_ffw_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//ml_drift_delegate/tflite:shared_const_tensor_map",
        "//tflite:builtin_ops",
        "//tflite/c:common",
        "//tflite/core/c:private_common",
        "@XNNPACK",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
    ],
)

cc_test(
    name = "qsa_composites_parser_test",
    srcs = ["qsa_composites_parser_test.cc"],
    deps = [
        ":add_values_to_cache_parser",
        ":qsa_indexer_update_parser",
        ":sparse_sdpa_transposed_parser",
        "//ml_drift_delegate/delegate/composite:qsa_indexer_update_parser",
        "//ml_drift_delegate/delegate/composite:sparse_sdpa_transposed_parser",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite/convert:convert_testing_utils",
        "//ml_drift_delegate/tflite/convert:stub_delegate",
        "//tflite:builtin_ops",
        "//tflite:framework_stable",
        "//tflite/c:common",
        "//tflite/core/c:private_common",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
    ],
)
