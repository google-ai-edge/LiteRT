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

#include <cstdint>
#include <memory>
#include <vector>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "llvm/ADT/ArrayRef.h"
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
absl::StatusOr<mlir::TensorType> GetTensorType(const tflite::TensorT& tensor,
                                               mlir::Builder builder,
                                               bool is_constant = false,
                                               bool is_intermediate = false,
                                               bool get_storage = false);

// Returns true if `tensor` is quantized with `BlockwiseQuantization` with a
// non-empty `block_shape`. Such tensors are imported with a
// `!tfl.blockwise_quant` element type. Blockwise quantized tensors that only
// set the legacy `block_size` are not covered.
bool IsBlockwiseQuantizedWithBlockShape(const tflite::TensorT& tensor);

// Returns the data of the tensor at the given index of the subgraph.
using TensorBufferResolver =
    absl::FunctionRef<absl::StatusOr<llvm::ArrayRef<uint8_t>>(int32_t)>;

// Returns the `!tfl.blockwise_quant` element type of `tensor`, which must
// satisfy `IsBlockwiseQuantizedWithBlockShape`. Its scales and zero points are
// read from the tensors of `subgraph_tensors` that the quantization parameters
// refer to, using `get_tensor_buffer` to fetch their data.
absl::StatusOr<mlir::Type> GetBlockwiseQuantizedType(
    const tflite::TensorT& tensor, mlir::Builder builder,
    mlir::Type storage_type,
    const std::vector<std::unique_ptr<tflite::TensorT>>& subgraph_tensors,
    TensorBufferResolver get_tensor_buffer);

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
