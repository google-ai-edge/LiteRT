# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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
# ==============================================================================

load("@org_tensorflow//tensorflow:tensorflow.bzl", "check_deps", "tf_cc_test")
load("@org_tensorflow//tensorflow:tensorflow.default.bzl", "tf_python_pybind_extension")
load("@org_tensorflow//tensorflow/core/platform:rules_cc.bzl", "cc_library")
load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")
load("@xla//xla/tsl/platform:build_config_root.bzl", "if_pywrap")

licenses(["notice"])

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = [
        ":friends",
        "@org_tensorflow//tensorflow:__pkg__",
    ],
)

package_group(
    name = "friends",
    packages = [
        "//litert/...",
        "//platforms/mtpu/tpug2/hippa/...",
        "//tflite/python/...",
        "//tflite/python/converter/...",
        "//tflite/toco/...",
    ],
)

cc_library(
    name = "tf_tfl_flatbuffer_helpers",
    srcs = ["tf_tfl_flatbuffer_helpers.cc"],
    hdrs = ["tf_tfl_flatbuffer_helpers.h"],
    deps = [
        "//tflite/converter:common",
        "//tflite/converter:converter_flags_proto_cc",
        "//tflite/converter:model_flags_proto_cc",
        "//tflite/converter:tensorflow_lite",
        "//tflite/converter:tf_to_tfl_flatbuffer",
        "//tflite/converter:types_proto_cc",
        "//tflite/converter/quantization/common/quantization_lib:quantization_config",
        "//tflite/converter/quantization/common/quantization_lib:tf_quantization_config",
        "//tflite/converter/tools/optimize:reduced_precision_metadata",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Support",
        "@org_tensorflow//tensorflow/compiler/mlir/quantization/tensorflow/python:py_function_lib",
        "@org_tensorflow//tensorflow/compiler/mlir/tensorflow:tensorflow_ops",
        "@org_tensorflow//tensorflow/core:core_cpu_base",
        "@org_tensorflow//tensorflow/core:framework",
        "@org_tensorflow//tensorflow/core:lib",
        "@org_tensorflow//tensorflow/core:protos_all_cc",
    ],
)

cc_library(
    name = "conversion_failure_reporter",
    srcs = [
        "conversion_failure_reporter.cc",
        "pass_debug_instrumentation.cc",
    ],
    hdrs = [
        "conversion_failure_reporter.h",
        "pass_debug_instrumentation.h",
    ],
    deps = [
        "//tflite/converter:file_utils",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/time",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:BytecodeWriter",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
    ],
)

cc_library(
    name = "preserve_regions",
    srcs = ["preserve_regions.cc"],
    hdrs = ["preserve_regions.h"],
    deps = [
        "//tflite/converter:tensorflow_lite_ops",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
    ],
)

tf_cc_test(
    name = "preserve_regions_test",
    srcs = ["preserve_regions_test.cc"],
    deps = [
        ":preserve_regions",
        "//tflite/converter:tensorflow_lite",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:Transforms",
        "@stablehlo//:stablehlo_ops",
    ],
)

cc_library(
    name = "stablehlo_tfl_pipeline",
    srcs = [
        "stablehlo_tfl_pipeline.cc",
    ],
    hdrs = [
        "stablehlo_tfl_pipeline.h",
    ],
    deps = [
        ":conversion_failure_reporter",
        ":preserve_regions",
        "//tflite/converter:cast_bf16_ops_to_f32",
        "//tflite/converter:cleanup_optimization_barrier",  # build_cleaner: keep (pass declared in tfl_passes.h)
        "//tflite/converter:converter_v2_options_proto_cc",
        "//tflite/converter:diagnostic_status_handler",
        "//tflite/converter:downcast_x64",
        "//tflite/converter:file_utils",
        "//tflite/converter:large_constant_fold",
        "//tflite/converter:legalize_jax_random",  # build_cleaner: keep (pass declared in tfl_passes.h)
        "//tflite/converter:optimize_broadcast_like_pass",
        "//tflite/converter:optimize_broadcast_like_pass_options",
        "//tflite/converter:pass_registry_utils",
        "//tflite/converter:strict_qdq_quantize_passes",  # build_cleaner: keep (pass declared in tfl_passes.h)
        "//tflite/converter:tensorflow_lite_ops",
        "//tflite/converter:tensorflow_lite_optimize",  # build_cleaner: keep (pass declared in tfl_passes.h)
        "//tflite/converter:tensorflow_lite_optimize_batch_matmul",  # build_cleaner: keep (pass declared in tfl_passes.h)
        "//tflite/converter:tensorflow_lite_push_transpose_through_ewise_pass",  # build_cleaner: keep (pass declared in tfl_passes.h)
        "//tflite/converter:tfl_passes",
        "//tflite/converter/core:macros",
        "//tflite/converter/debug:debug_options_proto_cc",
        "//tflite/converter/debug:pass_manager_debug",
        "//tflite/converter/export",
        "//tflite/converter/metrics:error_collector_inst",
        "//tflite/converter/quantization/ir:QuantOps",
        "//tflite/converter/stablehlo:build_stablehlo_composite",
        "//tflite/converter/stablehlo:chlo_recompose_ops",
        "//tflite/converter/stablehlo:compose_uniform_quantized_type_pass",
        "//tflite/converter/stablehlo:composite_lowering",
        "//tflite/converter/stablehlo:drop_shape_assertions",
        "//tflite/converter/stablehlo:legalize_stablehlo_composite_to_tfl_custom",
        "//tflite/converter/stablehlo:legalize_stablehlo_to_vhlo_pass",
        "//tflite/converter/stablehlo:legalize_vhlo_quant_custom_calls",
        "//tflite/converter/stablehlo:optimize",
        "//tflite/converter/stablehlo:optimize_layout",
        "//tflite/converter/stablehlo:prepare_hlo",
        "//tflite/converter/stablehlo:stablehlo_fuse_convolution_pass",
        "//tflite/converter/stablehlo:stablehlo_unfuse_batch_norm_pass",
        "//tflite/converter/stablehlo:tfl_legalize_chlo",
        "//tflite/converter/stablehlo:tfl_legalize_hlo",
        "//tflite/converter/stablehlo:unfold_splat_constant_pass",
        "//tflite/converter/stablehlo:uniform_quantized_stablehlo_to_tfl_pass",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncExtensions",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:ReconcileUnrealizedCasts",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:Transforms",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:stablehlo_passes",
        "@stablehlo//:vhlo_ops",
    ],
)

cc_library(
    name = "mlir_bytecode_to_tflite",
    srcs = ["mlir_bytecode_to_tflite.cc"],
    hdrs = ["mlir_bytecode_to_tflite.h"],
    deps = [
        ":slim_model_importer",
        ":stablehlo_tfl_pipeline",
        "//tflite/converter:converter_v2_options_proto_cc",
        "//tflite/converter:tensorflow_lite_ops",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:vhlo_ops",
    ],
)

# The StableHLO -> TFLite (use_v2) converter must not pull in TensorFlow (the TF
# dialect and core libraries, the TF quantizer, MHLO, TSL file I/O). check_deps
# only matches the exact labels listed below.
check_deps(
    name = "mlir_bytecode_to_tflite_check_deps",
    disallowed_deps = [
        "@org_tensorflow//tensorflow/compiler/mlir/quantization/common:uniform_quantized_types",
        "@org_tensorflow//tensorflow/compiler/mlir/quantization/common/ir:QuantOps",
        "@org_tensorflow//tensorflow/compiler/mlir/tensorflow",
        "@org_tensorflow//tensorflow/compiler/mlir/tensorflow:convert_tensor",
        "@org_tensorflow//tensorflow/compiler/mlir/tensorflow:dynamic_shape_utils",
        "@org_tensorflow//tensorflow/compiler/mlir/tensorflow:error_util",
        "@org_tensorflow//tensorflow/compiler/mlir/tensorflow:mangling_util",
        "@org_tensorflow//tensorflow/compiler/mlir/tensorflow:tensorflow_attributes",
        "@org_tensorflow//tensorflow/compiler/mlir/tensorflow:tensorflow_ops_td_files",
        "@org_tensorflow//tensorflow/compiler/mlir/tensorflow:tensorflow_types",
        "@org_tensorflow//tensorflow/compiler/mlir/tools/optimize:quantization_utils",
        "@xla//xla/mlir_hlo",
        "@xla//xla/mlir_hlo:mhlo_passes",
        "@xla//xla/mlir_hlo:stablehlo_extension_passes",
        "@xla//xla/tsl/lib/io:buffered_file",
        "@xla//xla/tsl/platform:env",
        "@xla//xla/tsl/platform:errors",
        "@org_tensorflow//tensorflow/core:framework",
        "@org_tensorflow//tensorflow/core:framework_lite",
        "@org_tensorflow//tensorflow/core:lib",
        "@org_tensorflow//tensorflow/core:protos_all_cc",
        "@org_tensorflow//tensorflow/core/ir/types:Dialect",
    ],
    deps = [":mlir_bytecode_to_tflite"],
)

cc_library(
    name = "converter_flags_to_v2_options",
    srcs = ["converter_flags_to_v2_options.cc"],
    hdrs = ["converter_flags_to_v2_options.h"],
    deps = [
        "//tflite/converter:converter_flags_proto_cc",
        "//tflite/converter:converter_v2_options_proto_cc",
        "//tflite/converter/debug:debug_options_proto_cc",
    ],
)

tf_cc_test(
    name = "converter_flags_to_v2_options_test",
    srcs = ["converter_flags_to_v2_options_test.cc"],
    deps = [
        ":converter_flags_to_v2_options",
        "//tflite/converter:converter_flags_proto_cc",
        "//tflite/converter:converter_v2_options_proto_cc",
        "//tflite/converter/debug:debug_options_proto_cc",
        "@com_google_googletest//:gtest_main",
    ],
)

tf_cc_test(
    name = "stablehlo_tfl_pipeline_test",
    srcs = ["stablehlo_tfl_pipeline_test.cc"],
    deps = [
        ":stablehlo_tfl_pipeline",
        "//tflite/converter:converter_v2_options_proto_cc",
        "//tflite/converter:tensorflow_lite",
        "//tflite/converter/schema:schema_fbs",
        "//tflite/converter/schema:schema_utils",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:vhlo_ops",
    ],
)

tf_cc_test(
    name = "conversion_failure_reporter_test",
    srcs = ["conversion_failure_reporter_test.cc"],
    deps = [
        ":conversion_failure_reporter",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@xla//xla/tsl/platform:env",
    ],
)

cc_library(
    name = "graphdef_to_tfl_flatbuffer",
    srcs = ["graphdef_to_tfl_flatbuffer.cc"],
    hdrs = [
        "graphdef_to_tfl_flatbuffer.h",
    ],
    deps = [
        ":tf_tfl_flatbuffer_helpers",
        "//tflite/converter:common",
        "//tflite/converter:converter_flags_proto_cc",
        "//tflite/converter:model_flags_proto_cc",
        "//tflite/converter:types_proto_cc",
        "//tflite/converter/quantization/common/quantization_lib:quantization_config",
        "@com_google_absl//absl/status",
        "@llvm-project//mlir:IR",
        "@org_tensorflow//tensorflow/compiler/mlir/tensorflow:mlir_roundtrip_flags",
        "@org_tensorflow//tensorflow/compiler/mlir/tensorflow/translate/tools:parsers",
        "@org_tensorflow//tensorflow/compiler/mlir/tf2xla/api/v2:graph_to_tf_executor",
        "@org_tensorflow//tensorflow/core:core_cpu_base",
        "@org_tensorflow//tensorflow/core:framework",
        "@org_tensorflow//tensorflow/core:lib",
        "@org_tensorflow//tensorflow/core:protos_all_cc",
    ],
)

cc_library(
    name = "saved_model_to_tfl_flatbuffer",
    srcs = ["saved_model_to_tfl_flatbuffer.cc"],
    hdrs = [
        "saved_model_to_tfl_flatbuffer.h",
    ],
    deps = [
        ":tf_tfl_flatbuffer_helpers",
        "//tflite/converter:common",
        "//tflite/converter:converter_flags_proto_cc",
        "//tflite/converter:model_flags_proto_cc",
        "//tflite/converter:tensorflow_lite",
        "//tflite/converter:tf_to_tfl_flatbuffer",
        "//tflite/converter:types_proto_cc",
        "//tflite/converter/quantization/common/quantization_lib:quantization_config",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@org_tensorflow//tensorflow/compiler/mlir/quantization/tensorflow/python:py_function_lib",
        "@org_tensorflow//tensorflow/compiler/mlir/tensorflow:mlir_roundtrip_flags",
        "@org_tensorflow//tensorflow/core:lib",
        "@org_tensorflow//tensorflow/core:protos_all_cc",
    ],
)

cc_library(
    name = "slim_model_importer",
    srcs = ["slim_model_importer.cc"],
    hdrs = ["slim_model_importer.h"],
    deps = [
        "//tflite/converter/stablehlo:drop_shape_assertions",
        "//tflite/converter/stablehlo:legalize_vhlo_quant_custom_calls",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:stablehlo_passes",
    ],
)

tf_cc_test(
    name = "slim_model_importer_test",
    srcs = ["slim_model_importer_test.cc"],
    deps = [
        ":slim_model_importer",
        "//tflite/converter:tensorflow_lite",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:vhlo_ops",
        "@xla//xla/tsl/platform:env",
    ],
)

cc_library(
    name = "jax_to_tfl_flatbuffer",
    srcs = ["jax_to_tfl_flatbuffer.cc"],
    hdrs = [
        "jax_to_tfl_flatbuffer.h",
    ],
    deps = [
        ":tf_tfl_flatbuffer_helpers",
        "//tflite/converter:common",
        "//tflite/converter:converter_flags_proto_cc",
        "//tflite/converter:model_flags_proto_cc",
        "//tflite/converter:tensorflow_lite",
        "//tflite/converter:types_proto_cc",
        "//tflite/converter/quantization/common/quantization_lib:quantization_config",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
        "@org_tensorflow//tensorflow/compiler/mlir/tensorflow:error_util",
        "@org_tensorflow//tensorflow/core:lib",
        "@org_tensorflow//tensorflow/core:protos_all_cc",
        "@xla//xla/hlo/parser:hlo_parser",
        "@xla//xla/hlo/translate:stablehlo",
        "@xla//xla/mlir_hlo:mhlo_passes",
        "@xla//xla/service:hlo_proto_cc",
    ],
)

# Smaller version of flatbuffer_translate which only converts flatbuffer to MLIR.
cc_library(
    name = "flatbuffer_to_mlir",
    srcs = [
        "flatbuffer_to_mlir.cc",
    ],
    hdrs = [
        "flatbuffer_to_mlir.h",
    ],
    deps = [
        "//tflite/converter:flatbuffer_export",
        "//tflite/converter:flatbuffer_import",
        "//tflite/converter:tensorflow_lite",
        "//tflite/converter/quantization/ir:QuantOps",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:BytecodeWriter",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TranslateLib",
        "@org_tensorflow//tensorflow/compiler/mlir:op_or_arg_name_mapper",
        "@org_tensorflow//tensorflow/compiler/mlir/tensorflow",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:vhlo_ops",
    ],
)

py_library(
    name = "wrap_converter",
    srcs = [
        "wrap_converter.py",
    ],
    strict_deps = True,
    # copybara:uncomment type_checking = False,
    deps = [
        ":_pywrap_converter_api",
        "@org_tensorflow//tensorflow/compiler/mlir/quantization/tensorflow/python:py_function_lib_py",
        "@org_tensorflow//tensorflow/python:pywrap_tensorflow",
    ] + if_pywrap(
        if_true = [] + select({
            "//conditions:default": [],
            # This reqirement is for LiteRT only as tensorflow/compiler/mlirt/lite is
            # duplicated in LiteRT/tflite/converter.
            "@org_tensorflow//tensorflow:disable_tf_lite_py": [
                "//tflite/python:pywrap_tflite",
            ],
        }),
    ),
)

config_setting(
    name = "tflite_convert_with_select_tf_ops",
    define_values = {"tflite_convert_with_select_tf_ops": "true"},
    visibility = ["//visibility:private"],
)

filegroup(
    name = "converter_python_api_hdrs",
    srcs = [
        "converter_python_api.h",
    ],
    visibility = ["//visibility:private"],
)

cc_library(
    name = "converter_python_api",
    srcs = ["converter_python_api.cc"],
    hdrs = ["converter_python_api.h"],
    features = ["-parse_headers"],
    visibility = [
        "//visibility:public",
    ],
    deps = [
        ":converter_flags_to_v2_options",
        ":flatbuffer_to_mlir",
        ":graphdef_to_tfl_flatbuffer",
        ":jax_to_tfl_flatbuffer",
        ":mlir_bytecode_to_tflite",
        ":saved_model_to_tfl_flatbuffer",
        ":slim_model_importer",
        ":tf_tfl_flatbuffer_helpers",
        "//tflite/converter:converter_flags_proto_cc",
        "//tflite/converter:model_flags_proto_cc",
        "//tflite/converter:types_proto_cc",
        "//tflite/converter/core:absl_error_model_builder",
        "//tflite/converter/debug:debug_options_proto_cc",
        "//tflite/converter/metrics:error_collector",
        "//tflite/converter/python/interpreter_wrapper:python_error_reporter",
        "//tflite/converter/python/interpreter_wrapper:python_utils",
        "//tflite/converter/quantization/lite:quantize_model",
        "//tflite/converter/schema:schema_fbs",
        "//tflite/converter/sparsity:sparsify_model",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_protobuf//:protobuf",
        "@com_google_protobuf//:protobuf_headers",
        "@flatbuffers//:runtime_cc",
        "@org_tensorflow//tensorflow/c:kernels",
        "@org_tensorflow//tensorflow/c:tf_status_headers",
        "@org_tensorflow//tensorflow/compiler/mlir/quantization/tensorflow/python:py_function_lib",
        "@org_tensorflow//tensorflow/core:framework",
        "@org_tensorflow//tensorflow/core:lib",
        "@org_tensorflow//tensorflow/core:protos_all_cc",
        "@xla//third_party/python_runtime:headers",  # build_cleaner: keep; DNR: b/35864863
        "@xla//xla/tsl/platform:status",
    ] + select({
        # This is required when running `tflite_convert` from `bazel`.
        # It requires to link with TensorFlow Ops to get the op definitions.
        ":tflite_convert_with_select_tf_ops": [
            "@org_tensorflow//tensorflow/core:ops",
        ],
        "//conditions:default": [],
    }),
    alwayslink = True,
)

tf_python_pybind_extension(
    name = "_pywrap_converter_api",
    srcs = [
        "converter_python_api_wrapper.cc",
    ],
    hdrs = [":converter_python_api_hdrs"],
    enable_stub_generation = True,
    pytype_srcs = [
        "_pywrap_converter_api.pyi",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":converter_python_api",
        "@org_tensorflow//tensorflow/compiler/mlir/quantization/tensorflow/python:py_function_lib",
        "@org_tensorflow//tensorflow/python/lib/core:pybind11_lib",
        "@pybind11",
        "@xla//third_party/python_runtime:headers",
    ],
)
