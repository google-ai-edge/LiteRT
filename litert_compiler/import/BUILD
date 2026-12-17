load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//litert_compiler:__subpackages__"],
)

# Imports TFLite flatbuffers into MLIR (TFLite, StableHLO and func ops).
cc_library(
    name = "flatbuffer_import",
    srcs = ["flatbuffer_import.cc"],
    hdrs = ["flatbuffer_import.h"],
    deps = [
        "//litert_compiler:const_tensor_utils",
        "//litert_compiler:convert_type",
        "//litert_compiler:flatbuffer_tflite_operator_readers",
        "//litert_compiler:shape_and_size_utils",
        "//litert_compiler:status_macros",
        "//litert_compiler:tensorflow_lite_ops",
        "//litert_compiler/quantization/common/quantization_lib",
        "//litert_compiler/quantization/ir:QuantOps",
        "//litert_compiler/stablehlo:legalize_stablehlo_to_vhlo_pass",
        "//tflite/converter/schema:debug_metadata_fbs_with_mutable",
        "//tflite/converter/schema:schema_fbs",
        "//tflite/converter/schema:schema_fbs_with_mutable",
        "//tflite/converter/schema:schema_utils",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@flatbuffers",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncExtensions",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:ReconcileUnrealizedCasts",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:vhlo_ops",
    ],
)

cc_test(
    name = "flatbuffer_import_test",
    srcs = ["flatbuffer_import_test.cc"],
    deps = [
        ":flatbuffer_import",
        "//litert_compiler:flatbuffer_tflite_operator_readers",
        "//litert_compiler:tensorflow_lite_ops",
        "//tflite/converter/schema:debug_metadata_fbs_with_mutable",
        "//tflite/converter/schema:schema_fbs",
        "//tflite/converter/schema:schema_fbs_with_mutable",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:vhlo_ops",
    ],
)
