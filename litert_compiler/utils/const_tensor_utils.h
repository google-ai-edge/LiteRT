/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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

// Helpers of the flatbuffer importer that build MLIR types and constant
// attributes from TFLite tensors and buffers.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_UTILS_CONST_TENSOR_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_UTILS_CONST_TENSOR_UTILS_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "tflite/converter/schema/schema_generated.h"

namespace mlir {
namespace litert_compiler::tfl {

bool IsQuantized(const tflite::TensorT& tensor);

absl::StatusOr<mlir::quant::QuantizedType> GetQuantizedType(
    const tflite::TensorT& tensor, mlir::Builder builder,
    bool is_constant = false, mlir::Type storage_type = {});

// Imports float tensor with calibration value into calibrated quantized type.
absl::StatusOr<mlir::quant::QuantizedType> GetCalibratedQuantizedType(
    const tflite::TensorT& tensor, mlir::Builder builder);

// Returns the type of `tensor`. STRING, RESOURCE and VARIANT tensors get the
// TFLite element types (`!tfl.string`, `!tfl.resource` and `!tfl.variant`).
// If `tensor.shape` is empty and either `is_constant` or `tensor.has_rank` is
// true, returns a rank-0 scalar tensor; otherwise prefers non-empty
// `tensor.shape_signature` over `tensor.shape`, mapping `-1` to
// `mlir::ShapedType::kDynamic` (or returns an unranked tensor if both are
// empty).
//
// Returns `InvalidArgumentError` if `HasBlockwiseQuantization(tensor)` is true
// and `get_storage` is false (callers must resolve `!tfl.blockwise_quant` with
// subgraph context via `GetBlockwiseQuantizedType`), if
// `tensor.variant_tensors` has more than one entry, or if any dimension of the
// selected shape (or of a ranked nested variant tensor shape) is less than
// `-1`.
absl::StatusOr<mlir::TensorType> GetTensorType(const tflite::TensorT& tensor,
                                               mlir::Builder builder,
                                               bool is_constant = false,
                                               bool is_intermediate = false,
                                               bool get_storage = false);

// Returns true if `tensor` has `BlockwiseQuantization` details (either with an
// explicit `block_shape` or with legacy `block_size`). Such tensors must be
// imported with a `!tfl.blockwise_quant` element type via
// `GetBlockwiseQuantizedType`.
bool HasBlockwiseQuantization(const tflite::TensorT& tensor);

// Resolves the N-D `block_shape` for a blockwise-quantized `tensor` given its
// resolved MLIR shape `tensor_shape` (using `mlir::ShapedType::kDynamic` for
// dynamic dimensions) and the static shape `scales_shape` of its scales tensor.
//
// If `BlockwiseQuantization.block_shape` is non-empty, validates that its rank
// matches both `tensor_shape` and `scales_shape` and that every entry is
// positive, then returns it. Otherwise derives `block_shape` from legacy
// `block_size`, `tensor_shape`, `scales_shape`, and
// `tensor.quantization->quantized_dimension`. For `tensor_shape.size() > 1`,
// accepts either a 1D flattened last-axis `scales_shape` matching
// `prod(tensor_shape[0..rank-2]) * ceil(tensor_shape[rank-1] / block_size)`
// (yielding `[1, ..., 1, block_size]`) or a rank-matched N-D `scales_shape`.
// Returns `InvalidArgumentError` if `block_shape` cannot be validly resolved.
absl::StatusOr<llvm::SmallVector<int64_t>> ResolveBlockwiseShape(
    const tflite::TensorT& tensor, llvm::ArrayRef<int64_t> tensor_shape,
    llvm::ArrayRef<int64_t> scales_shape);

// Returns the data of the tensor at the given index of the subgraph.
using TensorBufferResolver =
    absl::FunctionRef<absl::StatusOr<llvm::ArrayRef<uint8_t>>(int32_t)>;

// Returns the `!tfl.blockwise_quant` element type of `tensor`, which must
// satisfy `HasBlockwiseQuantization`, validated against its resolved MLIR shape
// `tensor_shape` (using `mlir::ShapedType::kDynamic` for dynamic dimensions).
// Its scales and zero points are read from `subgraph_tensors` via
// `get_tensor_buffer`. For legacy `block_size` quantization with rank > 1 and
// 1D flattened `scales`, reshapes `scales` (and matching full-grid or
// single-element 1D `zero_points`) to the inferred N-D block grid shape.
absl::StatusOr<mlir::Type> GetBlockwiseQuantizedType(
    const tflite::TensorT& tensor, llvm::ArrayRef<int64_t> tensor_shape,
    mlir::Builder builder, mlir::Type storage_type,
    const std::vector<std::unique_ptr<tflite::TensorT>>& subgraph_tensors,
    TensorBufferResolver get_tensor_buffer);

// Returns the packed byte size of a statically shaped integer or floating-point
// tensor (rounding up for sub-byte widths >= 2; `i1` uses 1 byte per element to
// match TFLite FlatBuffer `TensorType_BOOL` encoding). Returns
// `InvalidArgumentError` if `tensor_type` is dynamic, uses any other element
// type, or overflows `int64_t` element counts, `uint64_t` bit counts, or
// `size_t` bytes.
absl::StatusOr<size_t> GetCheckedTensorSizeInBytes(
    mlir::RankedTensorType tensor_type);

// Gets a constant splat for the given value of type. Requires value to be of
// type static shaped RankedTensorType. `unique_index` is used to get the unique
// value for the attribute.
mlir::ElementsAttr GetSplat(mlir::RankedTensorType type, int unique_index,
                            mlir::Builder builder);

absl::StatusOr<mlir::ElementsAttr> ConvertIntBuffer(
    mlir::RankedTensorType shaped_type, llvm::ArrayRef<uint8_t> buffer,
    bool truncate = false);

absl::StatusOr<mlir::ElementsAttr> ConvertFloatBuffer(
    mlir::RankedTensorType shaped_type, llvm::ArrayRef<uint8_t> buffer);

// Decodes a TFLite string buffer (the number of strings, their offsets, then
// their bytes; see tflite::DynamicBuffer) into a string attribute of
// `shaped_type`.
absl::StatusOr<mlir::ElementsAttr> ConvertStringBuffer(
    mlir::RankedTensorType shaped_type, llvm::ArrayRef<uint8_t> buffer);

}  // namespace litert_compiler::tfl
}  // namespace mlir

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_UTILS_CONST_TENSOR_UTILS_H_
