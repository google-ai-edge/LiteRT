# Copyright 2024 Google LLC.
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
load("//litert/build_common:litert_build_defs.bzl", "cc_library_with_testonly_vis")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = [
        # copybara:uncomment_begin(oss litert)
        # "//litert:litert_internal_users",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
)

cc_library_with_testonly_vis(
    name = "model",
    srcs = [
        "model.cc",
        "subgraph_call_graph.cc",
        "subgraph_refs.cc",
    ],
    hdrs = [
        "model.h",
        "subgraph_call_graph.h",
        "subgraph_refs.h",
        "//litert/c:litert_model_hdrs",
    ],
    vis = [
        "//litert:litert_internal_users",
        # TODO: This needs to be removed.
        "//litert/vendors/qualcomm/compiler:__pkg__",
    ],
    deps = [
        ":buffer_manager",
        ":ir_allocator",
        "//litert/c:litert_common",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_c_types_printing",
        "//litert/cc/internal:litert_consts",
        "//litert/cc/internal:litert_detail",
        "//litert/cc/internal:litert_logging",
        "//litert/core:build_stamp",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/converter/core:model_builder_base",
        "//tflite/converter/schema:schema_fbs",
        "//tflite/core/c:private_c_api_types",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "subgraph_refs_test",
    srcs = ["subgraph_refs_test.cc"],
    deps = [
        ":model",
        "@com_google_googletest//:gtest_main",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/core/util:flatbuffer_tools",
        "//litert/test:matchers",
        "//tflite/converter/schema:schema_fbs",
        # copybara:uncomment_begin(google-only)
        # "@com_google_absl//absl/container:flat_hash_set",
        # "@com_google_absl//absl/strings",
        # "@com_google_absl//absl/strings:string_view",
        # "@flatbuffers//include/flatbuffers:reflection_generated",
        # "//tflite/converter/schema:schema_reflection_data",
        # copybara:uncomment_end
    ],
)

cc_test(
    name = "subgraph_call_graph_test",
    srcs = ["subgraph_call_graph_test.cc"],
    deps = [
        ":model",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/core/util:flatbuffer_tools",
        "//litert/test:matchers",
        "//tflite/converter/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "model_test",
    srcs = ["model_test.cc"],
    data = [
        "//litert/test:testdata/simple_model.tflite",
    ],
    deps = [
        ":buffer_manager",
        ":model",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/core:build_stamp",
        "//litert/core/util:flatbuffer_tools",
        "//litert/test:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "model_load",
    srcs = ["model_load.cc"],
    hdrs = ["model_load.h"],
    copts = select({
        "//litert:without_builtin_ops": [
            "-DLITERT_NO_BUILTIN_OPS",
        ],
        "//conditions:default": [],
    }),
    deps = [
        ":buffer_manager",
        ":flatbuffer_to_litert",
        ":model",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/core:build_stamp",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/converter:allocation",
        "//tflite/converter/core:model_builder_base",
        "//tflite/core/api",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ] + select({
        "//litert:without_builtin_ops": [],
        "//conditions:default": [
            "//litert/core:dispatch_op_schema",
        ],
    }),
)

cc_test(
    name = "model_file_test",
    srcs = ["model_file_test.cc"],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/test:tflite_test_data",
    ],
    deps = [
        ":buffer_manager",
        ":graph_validation",
        ":model",
        ":model_file_test_util",
        ":model_load",
        ":model_serialize",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_consts",
        "//litert/cc/internal:litert_extended_model",
        "//litert/cc/internal:litert_model_predicates",
        "//litert/core:dispatch_op_schema",
        "//litert/core/util:flatbuffer_tools",
        "//litert/test:common",
        "//litert/test:load_test_model",
        "//litert/test:matchers",
        "//litert/test:test_models",
        "//tflite/converter/schema:schema_fbs_with_mutable",
        "//tflite/schema:schema_fbs_with_mutable",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "model_serialize",
    srcs = ["model_serialize.cc"],
    hdrs = ["model_serialize.h"],
    deps = [
        ":litert_to_flatbuffer",
        ":model",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/core:build_stamp",
        "//litert/core:dispatch_op_schema",
        "//litert/core:insert_order_map",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/schema:schema_fbs_with_mutable",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_check",
    ],
)

cc_library(
    name = "flatbuffer_to_litert",
    srcs = ["flatbuffer_to_litert.cc"],
    hdrs = ["flatbuffer_to_litert.h"],
    deps = [
        ":model",
        "//litert/c:litert_common",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_layout",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "flatbuffer_to_litert_test",
    srcs = ["flatbuffer_to_litert_test.cc"],
    deps = [
        ":flatbuffer_to_litert",
        "//litert/c:litert_common",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/converter/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_library(
    name = "litert_to_flatbuffer",
    srcs = ["litert_to_flatbuffer.cc"],
    hdrs = ["litert_to_flatbuffer.h"],
    deps = [
        ":model",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "litert_to_flatbuffer_test",
    srcs = ["litert_to_flatbuffer_test.cc"],
    deps = [
        ":litert_to_flatbuffer",
        ":model",
        "//litert/c:litert_common",
        "//litert/c:litert_model",
        "//litert/cc:litert_layout",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/converter/schema:schema_fbs",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "model_buffer",
    srcs = ["model_buffer.cc"],
    hdrs = ["model_buffer.h"],
    deps = [
        ":model",
        ":model_load",
        ":model_serialize",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/core:filesystem",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "model_file_test_util",
    testonly = 1,
    srcs = ["model_file_test_util.cc"],
    hdrs = ["model_file_test_util.h"],
    deps = [
        ":flatbuffer_to_litert",
        ":model",
        "//litert/c/internal:litert_logging",
        "//litert/cc/internal:litert_detail",
        "//litert/core/util:flatbuffer_tools",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ir_allocator",
    hdrs = ["ir_allocator.h"],
    deps = ["@com_google_absl//absl/types:span"],
)

cc_test(
    name = "ir_allocator_test",
    srcs = ["ir_allocator_test.cc"],
    deps = [
        ":ir_allocator",
        ":model",
        "//litert/c:litert_op_code",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "graph_validation",
    srcs = ["graph_validation.cc"],
    hdrs = ["graph_validation.h"],
    deps = [
        ":model",
        "//litert/c/internal:litert_logging",
        "//litert/cc/internal:litert_detail",
    ],
)

cc_library(
    name = "buffer_manager",
    hdrs = ["buffer_manager.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
    ],
)

cc_library(
    name = "shape_inference",
    srcs = ["shape_inference.cc"],
    hdrs = ["shape_inference.h"],
    deps = [
        ":model",
        ":ops_broadcast_args",
        ":ops_broadcast_to",
        ":ops_concatenation",
        ":ops_convolution",
        ":ops_expand_dims",
        ":ops_fill",
        ":ops_gather",
        ":ops_matmul",
        ":ops_one_hot",
        ":ops_pack",
        ":ops_pad",
        ":ops_pooling",
        ":ops_range",
        ":ops_reductions",
        ":ops_reshape",
        ":ops_select",
        ":ops_shape",
        ":ops_simple_binary",
        ":ops_simple_unary",
        ":ops_slice",
        ":ops_spatial",
        ":ops_split",
        ":ops_squeeze",
        ":ops_tile",
        ":ops_topk",
        ":ops_transpose",
        ":ops_unpack",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/core/util:flatbuffer_tools",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "shape_inference_test",
    srcs = ["shape_inference_test.cc"],
    deps = [
        ":model",
        ":shape_inference",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/util:flatbuffer_tools_testonly",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "model_graph_test",
    srcs = ["model_graph_test.cc"],
    deps = [
        ":graph_validation",
        ":ir_allocator",
        ":model",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "model_buffer_test",
    srcs = ["model_buffer_test.cc"],
    copts = select({
        "//litert:without_builtin_ops": ["-DLITERT_NO_BUILTIN_OPS"],
        "//conditions:default": [],
    }),
    deps = [
        ":model",
        ":model_buffer",
        ":model_load",
        "//litert/c:litert_op_code",
        "//litert/core:dispatch_op_schema",
        "//litert/test:common",
        "//litert/test:simple_cascade_model_npu",
        "//litert/test:simple_model_npu",
        "//tflite:framework",
        "//tflite:model_builder",
        "//tflite/c:c_api_opaque",
        "//tflite/c:common",
        "//tflite/converter:allocation",
        "//tflite/core:private_cc_api_stable",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ] + select({
        "//litert:without_builtin_ops": [],
        "//conditions:default": ["//tflite/kernels:builtin_ops"],
    }),
)

cc_test(
    name = "buffer_manager_test",
    srcs = ["buffer_manager_test.cc"],
    deps = [
        ":buffer_manager",
        "//litert/cc:litert_buffer_ref",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "builder_test",
    srcs = ["builder_test.cc"],
    deps = [
        ":buffer_manager",
        ":model",
        ":model_load",
        ":model_serialize",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_macros",
        "//litert/core/util:flatbuffer_tools_testonly",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "op_shape_inference_utils",
    hdrs = ["ops/op_shape_inference_utils.h"],
    deps = [
        "//tflite/schema:schema_fbs",
        "@SafeInt",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_reference_numeric_utils",
    hdrs = ["ops/reference_numeric_utils.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/core/util:tensor_type_util",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "ops_reference_numeric_utils_test",
    srcs = ["ops/reference_numeric_utils_test.cc"],
    deps = [
        ":ops_reference_numeric_utils",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/test:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "shape_inference_types",
    hdrs = ["shape_inference_types.h"],
    deps = [
        ":model",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/core/util:flatbuffer_tools",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_simple_binary",
    hdrs = ["ops/simple_binary.h"],
    deps = [
        ":model",
        ":ops_reference_numeric_utils",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/core/util:tensor_layout_util",
        "//tflite/converter/schema:schema_fbs",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_simple_unary",
    hdrs = ["ops/simple_unary.h"],
    deps = [
        ":model",
        ":ops_reference_numeric_utils",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/cc/internal:litert_consts",
        "//litert/core/util:tensor_layout_util",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_broadcast_to",
    hdrs = ["ops/broadcast_to.h"],
    deps = [
        ":model",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/core/util:tensor_layout_util",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_concatenation",
    hdrs = ["ops/concatenation.h"],
    deps = [
        ":model",
        ":ops_simple_binary",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//tflite/converter/schema:schema_fbs",
        "@SafeInt",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_convolution",
    hdrs = ["ops/convolution.h"],
    deps = [
        ":model",
        ":op_shape_inference_utils",
        ":ops_reference_numeric_utils",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/core/util:tensor_layout_util",
        "//tflite/schema:schema_fbs",
        "@SafeInt",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_gather",
    hdrs = ["ops/gather.h"],
    deps = [
        ":model",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/cc:litert_expected",
        "//litert/cc/internal:litert_consts",
        "//litert/core/util:tensor_layout_util",
        "//litert/core/util:tensor_type_util",
        "@SafeInt",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_pack",
    hdrs = ["ops/pack.h"],
    deps = [
        ":model",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/core/util:tensor_layout_util",
        "@SafeInt",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_matmul",
    hdrs = ["ops/matmul.h"],
    deps = [
        ":model",
        ":ops_simple_binary",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//tflite/converter/schema:schema_fbs",
        "@SafeInt",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_pad",
    hdrs = ["ops/pad.h"],
    deps = [
        ":model",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc/internal:litert_consts",
        "//litert/core/util:tensor_layout_util",
        "@SafeInt",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_pooling",
    hdrs = ["ops/pooling.h"],
    deps = [
        ":model",
        ":op_shape_inference_utils",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_one_hot",
    hdrs = ["ops/one_hot.h"],
    deps = [
        ":model",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//tflite/converter/schema:schema_fbs",
        "@SafeInt",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_reductions",
    hdrs = ["ops/reductions.h"],
    deps = [
        ":model",
        ":ops_reference_numeric_utils",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/cc:litert_expected",
        "//litert/core/util:tensor_layout_util",
        "//tflite/kernels/internal:reference_base",
        "//tflite/kernels/internal:types",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_reshape",
    hdrs = ["ops/reshape.h"],
    deps = [
        ":model",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "@SafeInt",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_select",
    hdrs = ["ops/select.h"],
    deps = [
        ":model",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc/internal:litert_consts",
        "//litert/core/util:tensor_layout_util",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_slice",
    hdrs = ["ops/slice.h"],
    deps = [
        ":model",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc/internal:litert_consts",
        "//litert/core/util:tensor_layout_util",
        "@SafeInt",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_spatial",
    hdrs = ["ops/spatial.h"],
    deps = [
        ":model",
        ":ops_reference_numeric_utils",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/core/util:tensor_layout_util",
        "@SafeInt",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_split",
    hdrs = ["ops/split.h"],
    deps = [
        ":model",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/cc:litert_expected",
        "//litert/cc/internal:litert_consts",
        "//litert/core/util:tensor_layout_util",
        "@SafeInt",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_fill",
    hdrs = ["ops/fill.h"],
    deps = [
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_transpose",
    hdrs = ["ops/transpose.h"],
    deps = [
        ":model",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//tensor:datatypes",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_unpack",
    hdrs = ["ops/unpack.h"],
    deps = [
        ":model",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/core/util:tensor_layout_util",
        "@SafeInt",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_expand_dims",
    hdrs = ["ops/expand_dims.h"],
    deps = [
        ":shape_inference_types",
        "//litert/c:litert_common",
        "@SafeInt",
        "@com_google_absl//absl/base:nullability",
    ],
)

cc_library(
    name = "ops_squeeze",
    hdrs = ["ops/squeeze.h"],
    deps = [
        ":shape_inference_types",
        "//litert/c:litert_common",
        "@SafeInt",
        "@com_google_absl//absl/base:nullability",
    ],
)

cc_library(
    name = "ops_range",
    hdrs = ["ops/range.h"],
    deps = [
        ":shape_inference_types",
        "//litert/c:litert_common",
    ],
)

cc_library(
    name = "ops_broadcast_args",
    hdrs = ["ops/broadcast_args.h"],
    deps = [
        ":shape_inference_types",
        "//litert/c:litert_common",
    ],
)

cc_library(
    name = "ops_topk",
    hdrs = ["ops/topk.h"],
    deps = [
        ":model",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "ops_shape",
    hdrs = ["ops/shape.h"],
    deps = [
        ":model",
        ":shape_inference_types",
        "//litert/c:litert_common",
    ],
)

cc_library(
    name = "ops_test_util",
    testonly = 1,
    hdrs = ["ops/test_util.h"],
    deps = [
        ":shape_inference_types",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/core/util:flatbuffer_tools_testonly",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "ops_shape_test",
    srcs = ["ops/shape_test.cc"],
    deps = [
        ":ops_shape",
        ":ops_test_util",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_expand_dims_test",
    srcs = ["ops/expand_dims_test.cc"],
    deps = [
        ":model",
        ":ops_expand_dims",
        ":shape_inference",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_squeeze_test",
    srcs = ["ops/squeeze_test.cc"],
    deps = [
        ":model",
        ":ops_squeeze",
        ":shape_inference",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/core/util:flatbuffer_tools_testonly",
        "//tflite/converter/schema:schema_fbs",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_range_test",
    srcs = ["ops/range_test.cc"],
    deps = [
        ":ops_range",
        ":ops_test_util",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_broadcast_args_test",
    srcs = ["ops/broadcast_args_test.cc"],
    deps = [
        ":ops_broadcast_args",
        ":ops_test_util",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_topk_test",
    srcs = ["ops/topk_test.cc"],
    deps = [
        ":model",
        ":ops_topk",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/cc:litert_buffer_ref",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_unpack_test",
    srcs = ["ops/unpack_test.cc"],
    deps = [
        ":model",
        ":ops_unpack",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/core/util:flatbuffer_tools",
        "//litert/test:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_transpose_test",
    srcs = ["ops/transpose_test.cc"],
    deps = [
        ":model",
        ":ops_transpose",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_split_test",
    srcs = ["ops/split_test.cc"],
    deps = [
        ":model",
        ":ops_split",
        ":ops_test_util",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/util:flatbuffer_tools",
        "//litert/test:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_fill_test",
    srcs = ["ops/fill_test.cc"],
    deps = [
        ":ops_fill",
        ":ops_test_util",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "ops_tile",
    hdrs = ["ops/tile.h"],
    deps = [
        ":model",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "@SafeInt",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "ops_tile_test",
    srcs = ["ops/tile_test.cc"],
    deps = [
        ":model",
        ":ops_test_util",
        ":ops_tile",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_spatial_test",
    srcs = ["ops/spatial_test.cc"],
    deps = [
        ":model",
        ":ops_reference_numeric_utils",
        ":ops_spatial",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/util:flatbuffer_tools_testonly",
        "//litert/test:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_slice_test",
    srcs = ["ops/slice_test.cc"],
    deps = [
        ":model",
        ":ops_slice",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/util:flatbuffer_tools_testonly",
        "//litert/test:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_select_test",
    srcs = ["ops/select_test.cc"],
    deps = [
        ":model",
        ":ops_select",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/core/util:tensor_layout_util",
        "//litert/test:matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_reshape_test",
    srcs = ["ops/reshape_test.cc"],
    deps = [
        ":model",
        ":ops_reshape",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/util:flatbuffer_tools_testonly",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_reductions_test",
    srcs = ["ops/reductions_test.cc"],
    deps = [
        ":model",
        ":ops_reductions",
        ":ops_reference_numeric_utils",
        ":ops_simple_unary",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/util:flatbuffer_tools_testonly",
        "//litert/test:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_pooling_test",
    srcs = ["ops/pooling_test.cc"],
    deps = [
        ":model",
        ":ops_pooling",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_pad_test",
    srcs = ["ops/pad_test.cc"],
    deps = [
        ":model",
        ":ops_pad",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/cc:litert_buffer_ref",
        "//litert/test:matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_matmul_test",
    srcs = ["ops/matmul_test.cc"],
    deps = [
        ":model",
        ":ops_matmul",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_pack_test",
    srcs = ["ops/pack_test.cc"],
    deps = [
        ":model",
        ":ops_pack",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/util:flatbuffer_tools",
        "//litert/test:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_gather_test",
    srcs = ["ops/gather_test.cc"],
    deps = [
        ":model",
        ":ops_gather",
        ":ops_test_util",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/core/util:flatbuffer_tools",
        "//litert/test:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_convolution_test",
    srcs = ["ops/convolution_test.cc"],
    deps = [
        ":model",
        ":ops_convolution",
        ":ops_reference_numeric_utils",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/util:flatbuffer_tools_testonly",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_depthwise_convolution_test",
    srcs = ["ops/depthwise_convolution_test.cc"],
    deps = [
        ":model",
        ":ops_convolution",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_concatenation_test",
    srcs = ["ops/concatenation_test.cc"],
    deps = [
        ":model",
        ":ops_concatenation",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_broadcast_to_test",
    srcs = ["ops/broadcast_to_test.cc"],
    deps = [
        ":model",
        ":ops_broadcast_to",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/util:tensor_layout_util",
        "//litert/test:matchers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_simple_binary_test",
    srcs = ["ops/simple_binary_test.cc"],
    deps = [
        ":model",
        ":ops_reference_numeric_utils",
        ":ops_simple_binary",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/core/util:tensor_layout_util",
        "//litert/test:matchers",
        "//tflite/converter/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ops_simple_unary_test",
    srcs = ["ops/simple_unary_test.cc"],
    deps = [
        ":model",
        ":ops_reference_numeric_utils",
        ":ops_simple_unary",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/core/util:tensor_layout_util",
        "//litert/test:matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "verifier",
    srcs = ["verifier.cc"],
    hdrs = ["verifier.h"],
    deps = [
        ":model",
        ":model_load",
        ":shape_inference",
        ":shape_inference_types",
        "//litert/c:litert_common",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/util:flatbuffer_tools",
        "//tflite:schema_fbs_version",
        "//tflite:stderr_reporter",
        "//tflite/core/api:error_reporter",
        "//tflite/core/api:verifier",
        "//tflite/schema:schema_fbs",
        "@SafeInt",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/numeric:bits",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_test(
    name = "verifier_test",
    srcs = ["verifier_test.cc"],
    deps = [
        ":model_load",
        ":verifier",
        "//litert/c:litert_op_code",
        "//tflite:stderr_reporter",
        "//tflite:version",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//:runtime_cc",
    ],
)
