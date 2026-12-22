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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GROUPED_BATCH_MATMUL_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GROUPED_BATCH_MATMUL_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include "absl/types/span.h"  // from @com_google_absl

// Plans rewriting a BATCH_MATMUL of the form
//   [b_0, ..., b_{p-1}, G, R, K] x [1..., G, K, N]  (or [1..., G, N, K] adj_y)
// with M = prod(b_i) > 1 and adj_x = false into one 3-D batched product:
//   [G, M * R, K] x [G, K, N] -> [G, M * R, N] -> [b_0, ..., b_{p-1}, G, R, N].
//
// Passing the unrewritten shapes directly to TensorRT's addMatrixMultiply
// broadcasts the right operand across the M leading batch entries, causing
// Myelin to replicate the group weights M-fold into workspace memory.
//
// Plain function over dimensions, without TensorRT or CUDA, so that a host
// test holds it.
namespace litert::nvidia {

inline constexpr size_t kMaxGroupedBatchMatmulRank = 8;

struct GroupedBatchMatmulPlan {
  int64_t m = 0;  // Product of LHS leading batch dimensions (M > 1).
  int64_t g = 0;  // Group dimension shared by LHS and RHS.
  int64_t r = 0;  // Rows per group per batch element.
  int64_t k = 0;  // Contracted dimension.
  int64_t n = 0;  // Output columns per group.
};

// Returns a rewrite plan when:
//  - `adj_x` is false;
//  - all dimensions of `lhs_dims` and `rhs_dims` are static (> 0) and ranks
//    are at most kMaxGroupedBatchMatmulRank;
//  - `rhs_dims` has rank in [3, lhs_dims.size()] with all dimensions before
//    its last three equal to 1, leaving [G, a, b] with (a, b) = (K, N) or
//    (N, K) under `adj_y`;
//  - `lhs_dims` has rank >= 4 with shape [b_0.., G, R, K], matching G and K,
//    and M = prod(b_i) > 1 (with M and M * R fitting in int64_t).
// Otherwise returns nullopt and the caller keeps the standard lowering.
inline std::optional<GroupedBatchMatmulPlan> PlanGroupedBatchMatmul(
    absl::Span<const int64_t> lhs_dims, absl::Span<const int64_t> rhs_dims,
    bool adj_x, bool adj_y) {
  if (adj_x || lhs_dims.size() < 4 || rhs_dims.size() < 3 ||
      rhs_dims.size() > lhs_dims.size() ||
      lhs_dims.size() > kMaxGroupedBatchMatmulRank) {
    return std::nullopt;
  }
  for (const int64_t d : lhs_dims) {
    if (d <= 0) {
      return std::nullopt;
    }
  }
  for (const int64_t d : rhs_dims) {
    if (d <= 0) {
      return std::nullopt;
    }
  }
  for (size_t i = 0; i + 3 < rhs_dims.size(); ++i) {
    if (rhs_dims[i] != 1) {
      return std::nullopt;
    }
  }
  const int64_t rhs_g = rhs_dims[rhs_dims.size() - 3];
  const int64_t rhs_a = rhs_dims[rhs_dims.size() - 2];
  const int64_t rhs_b = rhs_dims[rhs_dims.size() - 1];
  const int64_t k = adj_y ? rhs_b : rhs_a;
  const int64_t n = adj_y ? rhs_a : rhs_b;

  const int64_t lhs_g = lhs_dims[lhs_dims.size() - 3];
  const int64_t r = lhs_dims[lhs_dims.size() - 2];
  const int64_t lhs_k = lhs_dims[lhs_dims.size() - 1];
  if (lhs_g != rhs_g || lhs_k != k) {
    return std::nullopt;
  }

  int64_t m = 1;
  for (size_t i = 0; i + 3 < lhs_dims.size(); ++i) {
    if (m > std::numeric_limits<int64_t>::max() / lhs_dims[i]) {
      return std::nullopt;
    }
    m *= lhs_dims[i];
  }
  if (m <= 1 || m > std::numeric_limits<int64_t>::max() / r) {
    return std::nullopt;
  }
  return GroupedBatchMatmulPlan{m, lhs_g, r, k, n};
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GROUPED_BATCH_MATMUL_H_
