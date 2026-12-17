/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

include "mlir/Pass/PassBase.td"

def LegalizeJaxRandomPass : Pass<"litert-tfl-legalize-random", "mlir::func::FuncOp"> {
  let summary = "Replace jax.random.uniform/normal with tfl.custom.";
  let constructor = "CreateLegalizeJaxRandomPass()";
  let dependentDialects = ["litert_compiler::tfl::TensorFlowLiteDialect", "stablehlo::StablehloDialect"];
}

def PostQuantizePass : Pass<"litert-tfl-post-quantize", "mlir::func::FuncOp"> {
  let summary = "Apply post quantization clean up after quantization.";
  let constructor = "CreatePostQuantizePass()";
  let options = [
      Option<"emit_quant_adaptor_ops_", "emit-quant-adaptor-ops",
             "bool", "false",
             "Enable canonicalization during optimization pass.">,
      Option<"enable_custom_op_no_side_effect_", "enable-no-side-effect",
            "std::string", "", "Specifies which custom ops are NoSideEffect.">,
  ];
}

def PostQuantizeRemoveQDQPass : Pass<"litert-tfl-post-quantize-remove-qdq", "mlir::func::FuncOp"> {
  let summary = "Remove qdq from input and output nodes after quantization.";
  let constructor = "CreatePostQuantizeRemoveQDQPass()";
}

def LowerQuantAnnotationsPass : Pass<"litert-tfl-lower-quant-annotations", "mlir::ModuleOp"> {
  let summary = "Lowers the quantization annotations marked by composites to the TFLite dialect.";
  let constructor = "CreateLowerQuantAnnotationsPass()";
  let dependentDialects = [
    "litert_compiler::tfl::TensorFlowLiteDialect",
    "mlir::quant::QuantDialect",
    "stablehlo::StablehloDialect"
  ];
}

def FoldStablehloConstantTransformsPass : Pass<"litert-tfl-fold-stablehlo-constant-transforms", "mlir::ModuleOp"> {
  let summary = "Folds stablehlo.transpose and stablehlo.reshape operations on constants.";
  let description = [{
      Unlike the upstream folders, this handles `DenseResourceElementsAttr`
      operands, which is what large weights are stored as by the time they
      reach this point in the pipeline. Reshapes reuse the input blob, and a
      blob shared by several constants is transposed once, in place when all
      of its users are folded the same way.
  }];
  let constructor = "CreateFoldStablehloConstantTransformsPass()";
  let dependentDialects = [
    "litert_compiler::tfl::TensorFlowLiteDialect",
    "mlir::arith::ArithDialect",
    "stablehlo::StablehloDialect"
  ];
}

def FuseA4W2DRQFullyConnectedPass : Pass<"litert-tfl-fuse-a4w2-drq-fully-connected", "mlir::func::FuncOp"> {
  let summary = "Collapses a blockwise a4w2 dynamic range quantized pattern into a single fully_connected.";
  let description = [{
      Matches a `blockwise_quantize` / `blockwise_dequantize` pair feeding the
      activations of a `tfl.fully_connected` whose filter is a
      `blockwise_dequantize` of an i2 constant, and rewrites it into one
      `tfl.fully_connected` with per-axis i2 weights and a `tfl.quant_spec`
      naming the contract the weight zero point selects:
      `cint2_fp32_int4_e8m0_drq` for the centered grid (zero point -0.5), or
      `int2_fp32_int4_e8m0_drq` for the plain grid (zero point 0 or absent).
  }];
  let constructor = "CreateFuseA4W2DRQFullyConnectedPass()";
  let dependentDialects = [
    "litert_compiler::tfl::TensorFlowLiteDialect",
    "mlir::quant::QuantDialect"
  ];
}

def LowerBlockwiseDequantizePass : Pass<"litert-tfl-lower-blockwise-dequantize", "mlir::func::FuncOp"> {
  let summary = "Lowers constant blockwise dequantizes to dequantizes of blockwise quantized constants.";
  let description = [{
      Rewrites a `tfl.blockwise_dequantize` whose input, scales and zero points
      are all constants into a `tfl.pseudo_qconst` with a
      `!tfl.blockwise_quant` element type feeding a `tfl.dequantize`. Unlike
      `tfl.blockwise_dequantize`, the result can be exported: the parameters
      are serialized as `BlockwiseQuantization` with a `block_shape`.
  }];
  let constructor = "CreateLowerBlockwiseDequantizePass()";
  let dependentDialects = [
    "litert_compiler::tfl::TensorFlowLiteDialect"
  ];
}

def FoldFp16CastsIntoFullyConnectedPass : Pass<"litert-tfl-fold-fp16-casts-into-fully-connected", "mlir::func::FuncOp"> {
  let summary = "Folds f16 <-> f32 casts around a float fully_connected into it.";
  let description = [{
      Rewrites `cast(f32 -> f16)(fully_connected(cast(f16 -> f32)(x), w, b))`
      into `fully_connected(x, w, b)` with an f16 result. The filter and bias
      keep their types, so the result is a mixed precision fully_connected
      (f16 activations, f32 or quantized weights) that only runtimes supporting
      that combination can execute.
  }];
  let constructor = "CreateFoldFp16CastsIntoFullyConnectedPass()";
  let dependentDialects = [
    "litert_compiler::tfl::TensorFlowLiteDialect"
  ];
}

def PropagateQParamsPass : Pass<"litert-tfl-propagate-qparams", "mlir::ModuleOp"> {
  let summary = "Propagates Quantization Parameters (scale and zero point) information through the graph.";
  let description = [{
      This transformation pass propagates the quantization parameters across
      operations in the TensorFlow Lite dialect.
  }];
  let constructor = "CreatePropagateQParamsPass()";
  let dependentDialects = [
    "litert_compiler::tfl::TensorFlowLiteDialect",
    "mlir::quant::QuantDialect"
  ];
}

def BiasQuantizerPass : Pass<"litert-tfl-bias-quantizer", "mlir::ModuleOp"> {
  let summary = "Quantizes bias tensors with respect to other tensors.";
  let description = [{
      This pass quantizes bias tensors based on the quantization parameters of
      other tensors in the same op.
  }];
  let constructor = "CreateBiasQuantizerPass()";
  let options = [
      Option<"enable_int8_input_float_output_", "enable-int8-input-float-output",
             "bool", "false",
             "If true, keep float biases for int8-input float-output "
             "FULLY_CONNECTED ops.">,
  ];
  let dependentDialects = [
    "litert_compiler::tfl::TensorFlowLiteDialect",
  ];
}

def FuseQDQPass : Pass<"litert-tfl-fuse-qdq", "mlir::ModuleOp"> {
  let summary = "Fuses dq and q ops before and after ops that can be quantized.";
  let description = [{
      Fuses dq and q ops before and after ops that can be quantized..
  }];
  let constructor = "CreateFuseQDQPass()";
  let options = [
      Option<"enable_int8_input_float_output_", "enable-int8-input-float-output",
             "bool", "false",
             "If true, fuse int8-input float-output FULLY_CONNECTED and "
             "BATCH_MATMUL ops.">,
  ];
  let dependentDialects = [
    "litert_compiler::tfl::TensorFlowLiteDialect",
  ];
}

def RuntimeVerifyPass : Pass<"litert-tfl-runtime-verify", "mlir::func::FuncOp"> {
  let summary = "TFLite runtime verification";
  let constructor = "CreateRuntimeVerifyPass()";
}

