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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_KV_ROW_CAST_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_KV_ROW_CAST_H_

#include <array>
#include <cstdint>

namespace litert::nvidia {

// Pure host predicate for the CAST to FLOAT16 that a model with FLOAT16 KV
// caches has between the op that makes a layer's key or value rows in FLOAT32
// and the cache update that stores them. A producer that can give the rows in
// FP16 itself makes the CAST redundant: FP16 rows are what the CAST makes of
// the FLOAT32 ones. The builder then reads the rows' cache update through the
// CAST and does not lower it.

enum class KvRowValueType {
  kFloat32,
  kFloat16,
  kOther,
};

// What the graph says of one of the two row tensors (the keys or the values)
// and of its reader.
struct KvRowCastDesc {
  // The rows as their producer declares them: [1, H, n, D].
  KvRowValueType rows_type = KvRowValueType::kOther;
  std::array<int32_t, 4> rows_dims = {};
  // The operands of ops that read the rows, and whether the rows are also an
  // output of the graph.
  int32_t readers = 0;
  bool rows_are_graph_output = false;
  // The one reader: whether it is a CAST of one input to one output, and
  // whether the partition lowers it as such (no other lowering has claimed
  // it).
  bool reader_is_cast = false;
  bool reader_is_unclaimed = false;
  // The CAST's result, and whether it is an output of the graph.
  KvRowValueType cast_type = KvRowValueType::kOther;
  std::array<int32_t, 4> cast_dims = {};
  bool cast_is_graph_output = false;
  // Either tensor carries quantization parameters.
  bool quantized = false;
};

// Whether the rows of `desc` reach their readers only through a CAST from
// FLOAT32 to FLOAT16 that keeps their shape.
inline bool IsKvRowCast(const KvRowCastDesc& desc) {
  if (desc.rows_type != KvRowValueType::kFloat32 ||
      desc.cast_type != KvRowValueType::kFloat16 || desc.quantized) {
    return false;
  }
  if (desc.readers != 1 || desc.rows_are_graph_output || !desc.reader_is_cast ||
      !desc.reader_is_unclaimed || desc.cast_is_graph_output) {
    return false;
  }
  for (int32_t d : desc.rows_dims) {
    if (d <= 0) {
      return false;
    }
  }
  return desc.rows_dims[0] == 1 && desc.cast_dims == desc.rows_dims;
}

// Whether both the keys and the values do: a producer gives both in one type,
// so one of the two alone keeps both CASTs.
inline bool AreKvRowCasts(const KvRowCastDesc& keys,
                          const KvRowCastDesc& values) {
  return IsKvRowCast(keys) && IsKvRowCast(values);
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_KV_ROW_CAST_H_
