load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//litert_compiler:__subpackages__"],
)

# MLIR opt driver for the LiteRT compiler. Registers only the dialects and
# passes owned by (or used by) litert_compiler.
cc_binary(
    name = "litert-compiler-opt",
    testonly = True,
    srcs = ["litert_compiler_opt_main.cc"],
    deps = [
        "//litert_compiler:legalize_jax_random",
        "//litert_compiler:runtime_verify",
        "//litert_compiler:strict_qdq_quantize_passes",
        "//litert_compiler:tensorflow_lite_ops",
        "//litert_compiler:tensorflow_lite_passes_inc_gen",
        "//litert_compiler:tfl_passes",
        "//litert_compiler/quantization/ir:QuantOps",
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
        "//litert_compiler/stablehlo:passes_inc_gen",
        "//litert_compiler/stablehlo:prepare_hlo",
        "//litert_compiler/stablehlo:stablehlo_fuse_convolution_pass",
        "//litert_compiler/stablehlo:stablehlo_unfuse_batch_norm_pass",
        "//litert_compiler/stablehlo:tfl_legalize_chlo",
        "//litert_compiler/stablehlo:tfl_legalize_hlo",
        "//litert_compiler/stablehlo:unfold_splat_constant_pass",
        "//litert_compiler/stablehlo:uniform_quantized_stablehlo_to_tfl_pass",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncExtensions",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:MlirOptLib",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:ReconcileUnrealizedCasts",
        "@llvm-project//mlir:ShapeDialect",
        "@llvm-project//mlir:Transforms",
        "@stablehlo//:register",
    ],
)
