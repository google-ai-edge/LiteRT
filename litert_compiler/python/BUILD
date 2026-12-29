load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
# copybara:uncomment load("@rules_python//python:py_test.bzl", "py_test")
# copybara:uncomment load("//third_party/nanobind_abseil/google:nanobind.bzl", "nanobind_extension")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//litert_compiler:__subpackages__"],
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
        "//litert_compiler:file_utils",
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
    name = "flatbuffer_to_mlir",
    srcs = ["flatbuffer_to_mlir.cc"],
    hdrs = ["flatbuffer_to_mlir.h"],
    deps = [
        "//litert_compiler:diagnostic_status_handler",
        "//litert_compiler:tensorflow_lite_ops",
        "//litert_compiler/export",
        "//litert_compiler/import:flatbuffer_import",
        "//litert_compiler/quantization/ir:QuantOps",
        "//litert_compiler/stablehlo:legalize_stablehlo_to_vhlo_pass",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:BytecodeWriter",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:ReconcileUnrealizedCasts",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:vhlo_ops",
    ],
)

cc_test(
    name = "flatbuffer_to_mlir_test",
    srcs = ["flatbuffer_to_mlir_test.cc"],
    deps = [
        ":flatbuffer_to_mlir",
        "//tflite/converter/schema:schema_fbs_with_mutable",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

cc_library(
    name = "mlir_bytecode_to_tflite",
    srcs = ["mlir_bytecode_to_tflite.cc"],
    hdrs = ["mlir_bytecode_to_tflite.h"],
    deps = [
        ":slim_model_importer",
        ":stablehlo_tfl_pipeline",
        "//litert_compiler:converter_v2_options",
        "//litert_compiler:tensorflow_lite_ops",
        "//litert_compiler/core:macros",
        "//litert_compiler/export",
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

cc_library(
    name = "preserve_regions",
    srcs = ["preserve_regions.cc"],
    hdrs = ["preserve_regions.h"],
    deps = [
        "//litert_compiler:tensorflow_lite_ops",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
    ],
)

cc_library(
    name = "slim_model_importer",
    srcs = ["slim_model_importer.cc"],
    hdrs = ["slim_model_importer.h"],
    deps = [
        "//litert_compiler/stablehlo:drop_shape_assertions",
        "//litert_compiler/stablehlo:legalize_vhlo_quant_custom_calls",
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
        "//litert_compiler:cast_bf16_ops_to_f32",
        "//litert_compiler:cleanup_optimization_barrier",  # build_cleaner: keep (pass declared in tfl_passes.h)
        "//litert_compiler:converter_v2_options",
        "//litert_compiler:diagnostic_status_handler",
        "//litert_compiler:downcast_x64",
        "//litert_compiler:file_utils",
        "//litert_compiler:large_constant_fold",
        "//litert_compiler:legalize_jax_random",  # build_cleaner: keep (pass declared in tfl_passes.h)
        "//litert_compiler:optimize_broadcast_like_pass",
        "//litert_compiler:optimize_broadcast_like_pass_options",
        "//litert_compiler:pass_registry_utils",
        "//litert_compiler:strict_qdq_quantize_passes",  # build_cleaner: keep (pass declared in tfl_passes.h)
        "//litert_compiler:tensorflow_lite_ops",
        "//litert_compiler:tensorflow_lite_optimize",  # build_cleaner: keep (pass declared in tfl_passes.h)
        "//litert_compiler:tensorflow_lite_optimize_batch_matmul",  # build_cleaner: keep (pass declared in tfl_passes.h)
        "//litert_compiler:tensorflow_lite_push_transpose_through_ewise_pass",  # build_cleaner: keep (pass declared in tfl_passes.h)
        "//litert_compiler:tfl_passes",
        "//litert_compiler/core:macros",
        "//litert_compiler/debug:debug_options",
        "//litert_compiler/debug:pass_manager_debug",
        "//litert_compiler/export",
        "//litert_compiler/stablehlo:build_stablehlo_composite",
        "//litert_compiler/stablehlo:chlo_recompose_ops",
        "//litert_compiler/stablehlo:compose_uniform_quantized_type_pass",
        "//litert_compiler/stablehlo:composite_lowering",
        "//litert_compiler/stablehlo:drop_shape_assertions",
        "//litert_compiler/stablehlo:legalize_stablehlo_composite_to_tfl_custom",
        "//litert_compiler/stablehlo:legalize_stablehlo_to_vhlo_pass",
        "//litert_compiler/stablehlo:legalize_vhlo_quant_custom_calls",
        "//litert_compiler/stablehlo:optimize",
        "//litert_compiler/stablehlo:optimize_layout",
        "//litert_compiler/stablehlo:prepare_hlo",
        "//litert_compiler/stablehlo:stablehlo_fuse_convolution_pass",
        "//litert_compiler/stablehlo:stablehlo_unfuse_batch_norm_pass",
        "//litert_compiler/stablehlo:tfl_legalize_chlo",
        "//litert_compiler/stablehlo:tfl_legalize_hlo",
        "//litert_compiler/stablehlo:unfold_splat_constant_pass",
        "//litert_compiler/stablehlo:uniform_quantized_stablehlo_to_tfl_pass",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:InliningUtils",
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

cc_test(
    name = "preserve_regions_test",
    srcs = ["preserve_regions_test.cc"],
    deps = [
        ":preserve_regions",
        "//litert_compiler:tensorflow_lite_ops",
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

cc_test(
    name = "stablehlo_tfl_pipeline_test",
    srcs = ["stablehlo_tfl_pipeline_test.cc"],
    deps = [
        ":stablehlo_tfl_pipeline",
        "//litert_compiler:converter_v2_options",
        "//litert_compiler:tensorflow_lite_ops",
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

cc_test(
    name = "conversion_failure_reporter_test",
    srcs = ["conversion_failure_reporter_test.cc"],
    deps = [
        ":conversion_failure_reporter",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
    ],
)

cc_test(
    name = "slim_model_importer_test",
    srcs = ["slim_model_importer_test.cc"],
    deps = [
        ":slim_model_importer",
        "//litert_compiler:tensorflow_lite_ops",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:vhlo_ops",
    ],
)

# copybara:uncomment_begin(until nanobind is wired into WORKSPACE)
# # Python module `_litert_compiler`: the Converter V2 entry point.
# nanobind_extension(
#     name = "_litert_compiler",
#     srcs = ["litert_compiler_ext.cc"],
#     features = ["-use_header_modules"],
#     module_name = "_litert_compiler",
#     visibility = [
#         "//litert_compiler:__subpackages__",
#         "//third_party/py/ai_edge_jax:__subpackages__",
#         "//third_party/py/keras/google:__pkg__",
#     ],
#     deps = [
#         ":flatbuffer_to_mlir",
#         ":mlir_bytecode_to_tflite",
#         "@com_google_absl//absl/base:no_destructor",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:statusor",
#         "@com_google_absl//absl/strings:string_view",
#         "@com_google_absl//absl/synchronization",
#         "//litert_compiler:converter_v2_options",
#     ],
# )
#
# py_test(
#     name = "litert_compiler_test",
#     srcs = ["litert_compiler_test.py"],
#     # copybara:uncomment type_checking = False,
#     deps = [
#         ":_litert_compiler",
#         "@absl_py//absl/testing:absltest",
#         "@absl_py//absl/testing:parameterized",
#     ],
# )
# copybara:uncomment_end
