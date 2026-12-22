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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LOGITS_ROWS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LOGITS_ROWS_H_

#include <cstddef>
#include <cstdint>
#include <optional>

#include "absl/types/span.h"  // from @com_google_absl

// Shape checks for the unnamed-output fallback of FindFp32LogitsHead
// (tensorrt_graph_builder.cc): matches decode (1 row) and small multi-row
// verify outputs (up to kMaxUnnamedLogitsRows rows) without taking prefill or
// changing quantized-weight heads.
//
// Plain functions over dimensions, without TensorRT or CUDA, so that a host
// test holds them.
namespace litert::nvidia {

inline constexpr int32_t kMaxUnnamedLogitsRows = 32;

// Returns the row count of a static tensor shaped [1.., rows, width] with
// 1 <= rows <= kMaxUnnamedLogitsRows and width > 0 (for rank 1, [width] has
// 1 row); nullopt otherwise.
inline std::optional<int32_t> LastAxisRows(absl::Span<const int32_t> dims) {
  if (dims.empty() || dims.back() <= 0) {
    return std::nullopt;
  }
  if (dims.size() == 1) {
    return 1;
  }
  for (size_t d = 0; d + 2 < dims.size(); ++d) {
    if (dims[d] != 1) {
      return std::nullopt;
    }
  }
  const int32_t rows = dims[dims.size() - 2];
  if (rows <= 0 || rows > kMaxUnnamedLogitsRows) {
    return std::nullopt;
  }
  return rows;
}

// Whether an unnamed output tensor is a candidate for FP32 logits lowering
// given the graph's `embeddings` input dimensions, the output dimensions, the
// head producer's weight dimensions, and whether those weights are unquantized
// float constants:
//  - both tensors shaped [1.., rows, width] with equal row counts <= 32;
//  - embedding width even;
//  - weights shaped [output width, embedding width];
//  - row counts above 1 require `float_weights` (1-row quantized heads keep
//    their existing rule; multi-row quantized heads are untouched).
inline bool UnnamedLogitsCandidate(absl::Span<const int32_t> embedding_dims,
                                   absl::Span<const int32_t> output_dims,
                                   absl::Span<const int32_t> weight_dims,
                                   bool float_weights) {
  const std::optional<int32_t> emb_rows = LastAxisRows(embedding_dims);
  const std::optional<int32_t> out_rows = LastAxisRows(output_dims);
  if (!emb_rows.has_value() || !out_rows.has_value()) {
    return false;
  }
  const int32_t emb_width = embedding_dims.back();
  const int32_t out_width = output_dims.back();
  if (emb_width % 2 != 0) {
    return false;
  }
  if (weight_dims.size() != 2 || weight_dims[0] != out_width ||
      weight_dims[1] != emb_width) {
    return false;
  }
  if (*emb_rows != *out_rows) {
    return false;
  }
  if (*out_rows > 1 && !float_weights) {
    return false;
  }
  return true;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LOGITS_ROWS_H_
