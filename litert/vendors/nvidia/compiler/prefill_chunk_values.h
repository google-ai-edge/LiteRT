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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_PREFILL_CHUNK_VALUES_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_PREFILL_CHUNK_VALUES_H_

#include <cstdint>
#include <optional>
#include <vector>

namespace litert::nvidia {

// Pure host predicate locating the chunk's own values, as rows [1, H, n, D],
// in a prefill attention block over a ring cache (FindPrefillAttentionBlocks).
// The block adds probs[..., S:] @ values of the chunk to the product over the
// cache, and the odml.cache_update of the same layer writes those values.
// Exports hand them to the two readers in one of two forms:
//
//   Rows:         product = batch_matmul(probs, v)            (no adjoint)
//                 update values = v
//   Cache layout: t = transpose(v, {0, 1, 3, 2})              ([1, H, D, n])
//                 product = batch_matmul(probs, t, adj_y)
//                 update values = transpose(t, {0, 1, 3, 2})
//
// with v [1, H, n, D] in both. Tensors are compared by identity only.

// A TRANSPOSE with a constant permutation.
struct PrefillChunkTranspose {
  const void* input = nullptr;
  std::vector<int32_t> input_dims;
  std::vector<int32_t> permutation;
};

struct PrefillChunkValuesDesc {
  // The product of the chunk's probabilities and values.
  bool adj_x = false;
  bool adj_y = false;
  const void* product_values = nullptr;  // its right operand
  // The TRANSPOSE that computes `product_values`, if one does.
  std::optional<PrefillChunkTranspose> product_transpose;
  // The values input of the odml.cache_update.
  const void* update_values = nullptr;
  // The TRANSPOSE that computes `update_values`, if one does.
  std::optional<PrefillChunkTranspose> update_transpose;
  // The block: cache heads H, chunk length n and head depth D.
  int32_t heads = 0;
  int32_t tokens = 0;
  int32_t depth = 0;
};

// The tensor that holds the chunk's values as rows.
enum class PrefillChunkValuesRows {
  kUpdateValues,           // `update_values`
  kProductTransposeInput,  // `product_transpose->input`
};

inline bool IsPrefillChunkLastAxesSwap(const PrefillChunkTranspose& transpose) {
  return transpose.permutation == std::vector<int32_t>{0, 1, 3, 2};
}

inline std::optional<PrefillChunkValuesRows> MatchPrefillChunkValues(
    const PrefillChunkValuesDesc& desc) {
  if (desc.product_values == nullptr || desc.update_values == nullptr ||
      desc.adj_x) {
    return std::nullopt;
  }
  if (!desc.adj_y) {
    if (desc.product_values != desc.update_values) {
      return std::nullopt;
    }
    return PrefillChunkValuesRows::kUpdateValues;
  }
  if (!desc.product_transpose.has_value() ||
      !desc.update_transpose.has_value()) {
    return std::nullopt;
  }
  const PrefillChunkTranspose& to_cache_layout = *desc.product_transpose;
  const PrefillChunkTranspose& to_rows = *desc.update_transpose;
  if (!IsPrefillChunkLastAxesSwap(to_cache_layout) ||
      !IsPrefillChunkLastAxesSwap(to_rows) ||
      to_rows.input != desc.product_values ||
      to_cache_layout.input == nullptr) {
    return std::nullopt;
  }
  if (desc.heads <= 0 || desc.tokens <= 0 || desc.depth <= 0 ||
      to_cache_layout.input_dims !=
          std::vector<int32_t>{1, desc.heads, desc.tokens, desc.depth}) {
    return std::nullopt;
  }
  return PrefillChunkValuesRows::kProductTransposeInput;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_PREFILL_CHUNK_VALUES_H_
