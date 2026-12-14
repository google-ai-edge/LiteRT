/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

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

def ComposeUniformQuantizedTypePass : Pass<"litert-compose-uniform-quantized-type", "ModuleOp"> {
  let summary = "Compose uniform quantized types in StableHLO.";
  let constructor = "mlir::litert_compiler::CreateComposeUniformQuantizedTypePass()";
  let description = [{
    Identifies uniform quantization patterns and composes them to uniform
    quantized types. This pass targets a specific set of models that are
    quantized from the framework level, which produces "decomposed"
    quantization patterns due to the limitations of the framework.

    In the long term it is desired that the framework produces uniform
    quantized types directly and deprecate this pass.

    The target patterns should have the following characteristics, with some
    variations depending on the op being quantized.

    * A tensor is quantized using a `func::FuncOp` whose name contains
      "uniform_quantize". The first argument is the tensor to be quantized,
      the second argument is the zero point constant (element type: int) and
      the third argument is the inverse scale constant (element type: float).
    * A tensor is dequantized using a `func::FuncOp` whose name contains
      "uniform_dequantize". The first argument is the tensor to be quantized,
      the second argument is the zero point constant (element type: int) and
      the third argument is the inverse scale constant (element type: float).
    * Inputs to the target quantized op is quantized and the outputs are
      dequantized.
    * All quantization parameters (zero points and scales) are available,
      usually as constants.

    The resulting pattern for a quantized op looks roughly as follows:

    ```
    %0 = stablehlo.constant() : () -> tensor<...x!quant.uniform<i8:f32:3 ...>>
    %1 = stablehlo.uniform_quantize %2 : (tensor<...xf32>) -> tensor<...x!quant.uniform<i8:f32 ...>>
    %3 = stablehlo.my_quantized_op(%1, %0) : (tensor<...x!quant.uniform<i8:f32 ...>>, tensor<...x!quant.uniform<i8:f32:3 ...>>) -> tensor<...x!quant.uniform<i8:f32 ...>>
    %4 = stablehlo.dequantize %3 : (tensor<...x!quant.uniform<i8:f32 ...>>) -> tensor<...xf32>
    ```
  }];
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "quant::QuantDialect",
  ];
}

def UniformQuantizedStableHloToTflPass
    : Pass<"litert-uniform-quantized-stablehlo-to-tfl", "mlir::func::FuncOp"> {
  let summary = "Converts StableHLO ops using uniform quantized types to equivalent TFL ops.";
  let constructor = "mlir::litert_compiler::CreateUniformQuantizedStableHloToTflPass()";
  let description = [{
    Converts StableHLO ops that accept or return uniform quantized types to
    equivalent ops in the TFLite dialect.
  }];
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "quant::QuantDialect",
    "mlir::litert_compiler::tfl::TFLDialect",
  ];
}

def LegalizeHloToTfLitePass : Pass<"litert-tfl-legalize-hlo", "mlir::ModuleOp"> {
  let summary = "Legalize from MHLO to the TFLite dialect";
  let dependentDialects = ["litert_compiler::tfl::TensorFlowLiteDialect"];
  let constructor = "mlir::litert_compiler::CreateLegalizeHloToTfLitePass()";
}

def LegalizeStablehloToVhloPass : Pass<"litert-stablehlo-legalize-vhlo", "ModuleOp"> {
  let summary = "Legalize StableHLO to VHLO for ODML.";
  let dependentDialects = ["mlir::vhlo::VhloDialect"];
}

def LegalizeVhloToStablehloPass : Pass<"litert-vhlo-legalize-stablehlo", "ModuleOp"> {
  let summary = "Legalize VHLO to StableHLO for ODML.";
  let dependentDialects = ["mlir::stablehlo::StablehloDialect"];
}

def LegalizeCompositeToCustomOpPass : Pass<"litert-stablehlo-composite-legalize-tfl-custom", "func::FuncOp"> {
  let summary = "Legalize supported StableHLO CompositeOps to TFL CustomOp";
  let dependentDialects = ["litert_compiler::tfl::TensorFlowLiteDialect"];
}

def UnfoldSplatConstantPass : Pass<"litert-unfold-splat-constant-pass", "ModuleOp"> {
  let summary = "Replaces a splat constant tensor with a BroadcastInDim op.";
  let constructor = "mlir::litert_compiler::CreateUnfoldSplatConstantPass()";
}

def CompositeLoweringPass : Pass<"litert-composite-lowering", "ModuleOp"> {
  let summary = "Lowers stablehlo composites directly to tflite ops (when possible).";
  let dependentDialects = ["mlir::stablehlo::StablehloDialect", "litert_compiler::tfl::TensorFlowLiteDialect"];
  let constructor = "mlir::litert_compiler::CreateCompositeLoweringPass()";
}

def TransposeCommuteOpsPass : Pass<"litert-transpose-commute-ops", "ModuleOp"> {
  let summary = "Move transpose through specific ops";
  let dependentDialects = ["mlir::stablehlo::StablehloDialect"];
  let constructor = "mlir::litert_compiler::CreateTransposeCommuteOpsPass()";
}

def ChloRecomposeOpsPass
    : Pass<"litert-tfl-chlo-recompose-ops", "mlir::func::FuncOp"> {
  let summary = "Recomposes CHLO ops serialized as stablehlo.composite ops.";
  let description = [{
    Replaces `stablehlo.composite "chlo.<op>"` ops (version 1), which
    serializers such as `jax.export` emit for CHLO ops that have no StableHLO
    equivalent, with the CHLO op.
  }];
  let constructor = "mlir::litert_compiler::CreateChloRecomposeOpsPass()";
  let dependentDialects = [
    "mlir::chlo::ChloDialect",
    "mlir::stablehlo::StablehloDialect",
  ];
}

def LegalizeChloToTflPass
    : Pass<"litert-tfl-legalize-chlo", "mlir::func::FuncOp"> {
  let summary = "Lower chlo directly to tfl.";
  let constructor = "mlir::litert_compiler::CreateLegalizeChloToTflPass()";
  let description = [{
    Decompose chlo ops directly to tflite. Additionally, apply any chlo/shlo->tflite
    patterns that must be applied before chlo->shlo decomposition.
  }];
  let dependentDialects = [
    "stablehlo::StablehloDialect",
    "mlir::litert_compiler::tfl::TensorFlowLiteDialect",
    "chlo::ChloDialect",
    "func::FuncDialect"
  ];
}

def SimplifyHloPass
    : Pass<"litert-simplify-hlo", "mlir::func::FuncOp"> {
  let summary = "Folds and simplifies StableHLO before prepare-hlo.";
  let constructor = "mlir::litert_compiler::CreateSimplifyHloPass()";
  let description = [{
    Runs StableHLO's aggressive folder (without float rewrites that may change
    numerics, and without the constant transpose folder) and canonicalization
    patterns. MHLO's folders and canonicalizations used to bring the graph into
    the canonical form the StableHLO->tfl legalization expects.
  }];
  let dependentDialects = [
    "mlir::stablehlo::StablehloDialect",
    "func::FuncDialect",
  ];
}

def PrepareHloPass
    : Pass<"litert-prepare-hlo", "mlir::func::FuncOp"> {
  let summary = "Prepare StableHLO for StableHLO->tfl legalization.";
  let constructor = "mlir::litert_compiler::CreatePrepareHloPass()";
  let description = [{
    Apply generic StableHLO->StableHLO rewrites to make the graph more amenable for
    legalizing to tfl.
  }];
  let dependentDialects = [
    "mlir::stablehlo::StablehloDialect",
    "func::FuncDialect",
    "litert_compiler::tfl::TensorFlowLiteDialect"
  ];
}

def BuildStableHLOCompositePass : Pass<"litert-build-stablehlo-composite", "ModuleOp"> {
  let summary = "Build stablehlo.composite from inlined stablehlo.custom_call mark_tensor ops.";
  let description = [{
    Build stablehlo.composite from inlined stablehlo.custom_call mark_tensor ops.
  }];
  let dependentDialects = ["func::FuncDialect", "stablehlo::StablehloDialect"];
}

def StablehloUnfuseBatchNormPass : Pass<"litert-stablehlo-unfuse-batch-norm", "mlir::func::FuncOp"> {
  let summary = "Unfuses stablehlo.batch_norm_(inference,training) ops into stablehlo arithmetic ops.";
  let dependentDialects = ["stablehlo::StablehloDialect", "mlir::shape::ShapeDialect"];
}

def StablehloFuseConvolutionPass : Pass<"litert-stablehlo-fuse-convolution", "mlir::func::FuncOp"> {
  let summary = "Fuses stablehlo.convolution and binary element-wise ops.";
}

def DropShapeAssertionsPass : Pass<"litert-drop-shape-assertions", "ModuleOp"> {
  let summary = "Drops vhlo/stablehlo custom calls targeting 'shape_assertion'.";
  let constructor = "mlir::litert_compiler::CreateDropShapeAssertionsPass()";
  let dependentDialects = ["mlir::vhlo::VhloDialect", "mlir::stablehlo::StablehloDialect"];
}

def LegalizeVhloQuantCustomCallsPass : Pass<"litert-legalize-vhlo-quant-custom-calls", "ModuleOp"> {
  let summary = "Legalizes vhlo custom calls for quantization ops to stablehlo.custom_call.";
  let constructor = "mlir::litert_compiler::CreateLegalizeVhloQuantCustomCallsPass()";
  let dependentDialects = ["mlir::vhlo::VhloDialect", "mlir::stablehlo::StablehloDialect"];
}
