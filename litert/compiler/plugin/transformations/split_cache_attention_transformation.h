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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_PLUGIN_TRANSFORMATIONS_SPLIT_CACHE_ATTENTION_TRANSFORMATION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_PLUGIN_TRANSFORMATIONS_SPLIT_CACHE_ATTENTION_TRANSFORMATION_H_

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"

namespace litert::internal {

// Native LiteRT compiler transformations that rewrite canonical
// (`k_ts_idx=2, v_ts_idx=3`) split-cache attention from standard attention
// (`adj_y = true` BatchMatmuls) into the mathematically equivalent transposed
// form (`(A B^T)^T = B A^T`) with `adj_x = false, adj_y = false` on all four
// cache and slice BatchMatmuls:
//
//   QK:
//     transposed_q       = Transpose(q [1, BK, GT, H], [0, 1, 3, 2])
//                        -> [1, BK, H, GT]
//     transposed_logits0 = BatchMatmul(k_past [1, BK, S, H],
//                                      transposed_q, F, F) -> [1, BK, S, GT]
//     transposed_logits1 = BatchMatmul(k_slice [1, BK, T, H],
//                                      transposed_q, F, F) -> [1, BK, T, GT]
//     transposed_logits  = Concat(transposed_logits0, transposed_logits1,
//                                 axis=2) -> [1, BK, S+T, GT]
//     logits             = Transpose(transposed_logits, [0, 1, 3, 2])
//                        -> [1, BK, GT, S+T]
//
//   PV:
//     transposed_probs    = Transpose(probs [1, BK, GT, S+T], [0, 1, 3, 2])
//                         -> [1, BK, S+T, GT]
//     transposed_probs0   = Slice(transposed_probs, [0, 0, 0, 0],
//                                 [1, BK, S, GT]) -> [1, BK, S, GT]
//     transposed_probs1   = Slice(transposed_probs, [0, 0, S, 0],
//                                 [1, BK, T, GT]) -> [1, BK, T, GT]
//     transposed_encoded0 = BatchMatmul(v_past [1, BK, H, S],
//                                       transposed_probs0, F, F)
//                         -> [1, BK, H, GT]
//     transposed_encoded1 = BatchMatmul(v_slice [1, BK, H, T],
//                                       transposed_probs1, F, F)
//                         -> [1, BK, H, GT]
//     transposed_encoded  = Add(transposed_encoded0, transposed_encoded1)
//                         -> [1, BK, H, GT]
//     encoded             = Transpose(transposed_encoded, [0, 1, 3, 2])
//                         -> [1, BK, GT, H]
//
// Backends that lower `adj_y = true` to a physical transpose of the right-hand
// operand (e.g. Qualcomm HTP) avoid transposing the O(S * H) KV cache this way,
// while signature I/O shapes, quantization parameters, and the auxiliary
// cache-update model stay canonical. Every tensor created by the rewrite has an
// explicit static shape and inherits per-tensor quantization from the tensor it
// replaces. Graphs that do not match (including swapped-KV `adj_y = false`
// models) are left unchanged.
//
// These are registered by the compiler plugin according to
// `LiteRtCompilerOptionsSplitCacheAttention`; see `GetNativeTransformations`.

// Rewrites decode attention (`T == 1`) when `S <= 2048` or `BK == 1`, and
// keeps prefill and long-context multi-KV-head decode as standard attention.
LiteRtStatus SplitCacheAttentionAdaptiveTransformation(
    const LiteRtCompilerContext* context, LiteRtBuilder builder, LiteRtOp op);

// Rewrites every matched split-cache attention shape.
LiteRtStatus SplitCacheAttentionTransposedTransformation(
    const LiteRtCompilerContext* context, LiteRtBuilder builder, LiteRtOp op);

}  // namespace litert::internal

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_PLUGIN_TRANSFORMATIONS_SPLIT_CACHE_ATTENTION_TRANSFORMATION_H_
