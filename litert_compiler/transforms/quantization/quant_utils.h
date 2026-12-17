/* Copyright 2025 The TensorFlow Authors. All Rights Reserved.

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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_QUANTIZATION_QUANT_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_QUANTIZATION_QUANT_UTILS_H_

#include <optional>

#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "litert_compiler/ir/tfl_ops.h"
#include "litert_compiler/quantization/common/quantization_lib/quantization_traits.h"
#include "litert_compiler/transforms/tfl_passes.h"  // IWYU pragma: keep

namespace mlir::litert_compiler::tfl {

inline constexpr char kPropagatedQuantizeOpAttr[] = "propagated";

std::optional<quant::QuantizedType> GetPropagatedType(
    SameScalesOpInterface same_scales_op);

// If `value` is the result of a DequantizeOp, returns the quantized type of the
// DequantizeOp's input. Otherwise, returns std::nullopt.
// The IR pattern looks like:
// ... -> [quantized type] -> DequantizeOp -> [value]
// Otherwise, returns std::nullopt.
std::optional<quant::QuantizedType> GetQTypeFromDefiningDequantize(
    mlir::Value value);

// If `value` has only one use and that use is a QuantizeOp, returns the
// quantized type of the QuantizeOp's result. Otherwise, returns std::nullopt.
// The single-use check is to avoid ambiguity in cases of fan-out.
// The IR pattern looks like:
// [value] -> QuantizeOp -> ...
std::optional<quant::QuantizedType> GetQTypeFromConsumingQuantize(
    mlir::Value value);

// Inserts a Quantize-Dequantize (QDQ) pair for a value.
// If `target_op` is provided, it only replaces the uses of `value` within
// `target_op`. Otherwise, it replaces all uses of `value` (except for the
// newly created Quantize op).
LogicalResult InsertQDQ(mlir::Value value, quant::QuantizedType qtype,
                        PatternRewriter& rewriter,
                        mlir::Operation* target_op = nullptr);

// Returns true if `op` is a `tfl.batch_matmul` or a `tfl.fully_connected` that
// the BATCH_MATMUL / FULLY_CONNECTED kernels can run with a blockwise quantized
// RHS / filter (operand 1): its LHS / input comes from a per-tensor signed int8
// `tfl.dequantize`, its result only feeds signed int8 `tfl.quantize` ops (or,
// when `allow_float_output` is true, is float32/float16 with no `tfl.quantize`
// users), and a `tfl.fully_connected` uses the default weights format and a
// fused activation the kernel supports.
bool IsInt8SrqBlockwiseWeightConsumer(mlir::Operation* op,
                                      bool allow_float_output = false);

// Returns true if `op` is a `tfl.fully_connected` or `tfl.batch_matmul` that
// can be fused into an int8-input, float32/float16-output quantized op: input 0
// comes from a per-tensor signed int8 `tfl.dequantize`, input 1 comes from a
// supported quantized `tfl.dequantize` (constant for blockwise BMM; constant or
// dynamic per-tensor signed int8 for affine BMM) or foldable
// `tfl.blockwise_dequantize`, and the result is float32/float16 with no
// `tfl.quantize` users.
bool IsInt8SrqFloatOutOp(mlir::Operation* op);

// Returns true if the FULLY_CONNECTED kernel can run `fc` with a blockwise
// quantized filter as far as its options go: the default weights format and a
// fused activation the kernel supports.
bool IsFullyConnectedBlockwiseFilterSupported(litert_compiler::tfl::FullyConnectedOp fc);

// Returns true if the FULLY_CONNECTED kernel can run `fc` as a dynamic range
// (hybrid) op with a blockwise quantized filter: its options are supported (see
// `IsFullyConnectedBlockwiseFilterSupported`), and its input, result and bias
// (if any) are float32. `asymmetric_quantize_inputs` is honored by the kernel.
bool IsDrqBlockwiseFilterConsumer(litert_compiler::tfl::FullyConnectedOp fc);

// Returns the constant elements defining `value`, or nullptr.
ElementsAttr GetConstantElements(mlir::Value value);

// Returns true if `bw_deq` dequantizes a constant integer tensor with constant
// scales and zero points (if any) into an f32 tensor (or f16 / bf16 if
// `allow_16_bit_float`), i.e. if it can be folded into a `!tfl.blockwise_quant`
// constant.
bool IsFoldableBlockwiseDequantize(litert_compiler::tfl::BlockwiseDequantizeOp bw_deq,
                                   bool allow_16_bit_float = false);

// Returns true if `operand` of `op` is a `tfl.blockwise_dequantize` with a
// float32 result (or float16 / bfloat16 if `allow_16_bit_float`; of rank 2 if
// `op` is a `tfl.fully_connected`) and constant integer values, scales and
// zero points (if any), i.e. one that can be folded into a
// `!tfl.blockwise_quant` constant.
bool IsConstantBlockwiseDequantizedFilter(mlir::Operation* op,
                                          mlir::Value operand,
                                          bool allow_16_bit_float = false);

// Reads the elements of a float constant (f16, bf16, f32 or f64), which may be
// a dense resource, as doubles. Returns std::nullopt for other attributes or
// element types, or a resource blob of the wrong size.
std::optional<SmallVector<double>> ReadFloatElementsAsDoubles(
    ElementsAttr attr);

// Returns true if `operand` at `operand_index` of `op` is a constant
// `tfl.blockwise_dequantize` that can be folded into a `!tfl.blockwise_quant`
// constant operand of `op` when `op` is SRQ quantized.
bool CanFoldBlockwiseWeightOperand(mlir::Operation* op, unsigned operand_index,
                                   mlir::Value operand,
                                   bool allow_float_output = false);

}  // namespace mlir::litert_compiler::tfl

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_QUANTIZATION_QUANT_UTILS_H_
