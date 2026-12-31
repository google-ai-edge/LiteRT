/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_UTILS_CONVERT_TYPE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_UTILS_CONVERT_TYPE_H_

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "tflite/converter/schema/schema_generated.h"

namespace mlir {
class Builder;
}  // namespace mlir

namespace mlir::litert_compiler::tflite_util {
// Convert the MLIR type to the corresponding TFLite tensor. Accepts both the
// TFLite element types (e.g. `!tfl.string`) and the matching `tf_type` types
// (e.g. `!tf_type.string`).
tflite::TensorType ConvertTypeToTensorType(mlir::Type type);

// Convert the scalar type of a TFlite tensor to the corresponding MLIR type.
// STRING, RESOURCE and VARIANT map to the TFLite element types (`!tfl.string`,
// `!tfl.resource` and `!tfl.variant`), which requires the TFLite dialect to be
// loaded. See `ConvertElementTypeToTfType` in tf_convert_type.h for the
// version that produces the `tf_type` types.
mlir::Type ConvertElementType(tflite::TensorType type, mlir::Builder builder);

// Returns element type from attribute Type 'type_attr'.
mlir::Type GetShapeStrippedType(mlir::TypeAttr type_attr);

// Returns true if 'val' is neither from a Quantize op nor quantized, or if its
// quantization element type matches 'qtype_attr'.
bool NotFromQuantOpOrSameQuantType(mlir::Value val, mlir::TypeAttr qtype_attr);

}  // namespace mlir::litert_compiler::tflite_util
#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_UTILS_CONVERT_TYPE_H_
