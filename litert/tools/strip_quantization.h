// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef ODML_LITERT_LITERT_TOOLS_STRIP_QUANTIZATION_H_
#define ODML_LITERT_LITERT_TOOLS_STRIP_QUANTIZATION_H_

#include <cstddef>

#include "litert/cc/litert_expected.h"
#include "litert/core/model/model.h"

namespace litert::tools {

struct StripQuantizationStats {
  // Tensors retyped from a quantized integer type to float32.
  size_t tensors_dequantized = 0;
  // Of those, the constant tensors whose data was dequantized.
  size_t constants_dequantized = 0;
  // Of those, the tensors that are subgraph inputs or outputs.
  size_t io_tensors_dequantized = 0;
  // QUANTIZE/DEQUANTIZE ops that became float32 -> float32 identities and
  // were removed.
  size_t qdq_ops_removed = 0;
  // QUANTIZE/DEQUANTIZE ops that could not be removed (e.g. a subgraph input
  // that is directly quantized into a subgraph output) and were turned into a
  // CAST instead.
  size_t qdq_ops_replaced_with_cast = 0;

  bool ModelModified() const {
    return tensors_dequantized > 0 || qdq_ops_removed > 0 ||
           qdq_ops_replaced_with_cast > 0;
  }
};

// Converts `model` into an equivalent float32 model:
//
// * Every tensor with affine (per-tensor or per-channel) quantization over an
//   integer storage type (int2/int4/int8/int16/int32/int64 or uint4/uint8/
//   uint16/uint32) is retyped to float32 and its quantization parameters are
//   removed. This includes subgraph and signature inputs and outputs, so the
//   I/O tensor types of the model change.
// * The data of such constant tensors is dequantized, i.e.
//   `float = (q - zero_point) * scale`, and appended to the flatbuffer when the
//   model is serialized.
// * QUANTIZE and DEQUANTIZE ops that become float32 -> float32 identities are
//   removed and their consumers read the op input directly. A subgraph output
//   produced by such an op is replaced by the op input, keeping the output's
//   tensor name, and signatures are updated accordingly. If that is not
//   possible, the op is replaced by an equivalent CAST.
//
// Tensors without quantization, or quantized tensors that already have a
// floating point type, are left untouched. Integer operands that ops read as
// raw values, such as indices or shapes, are expected not to be quantized.
//
// Fails with kLiteRtStatusErrorUnsupported, without modifying `model`, if the
// model uses block-wise quantization, unresolved external constant data,
// quantization over a storage type other than the ones listed above, a CAST or
// BITCAST of a quantized tensor (which uses its raw integer values), or a
// control flow op whose operands and called subgraph inputs or outputs are not
// quantized alike. Also fails if the dequantized constants would be more than
// 16x (int2 -> float32) larger than the constant data they are dequantized
// from, e.g. because many constants alias one buffer with different
// quantization.
Expected<StripQuantizationStats> StripQuantization(LiteRtModelT& model);

}  // namespace litert::tools

#endif  // ODML_LITERT_LITERT_TOOLS_STRIP_QUANTIZATION_H_
