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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_SCALED_DOT_PRODUCT_ATTENTION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_SCALED_DOT_PRODUCT_ATTENTION_H_

// Pure host predicate recognizing unmasked, stateless
// `odml.scaled_dot_product_attention` composites:
//   output = softmax(scale * Q @ K^T) @ V
// with inputs Q [B, T, N_q, D], K [B, S, N_kv, D], V [B, S, N_kv, D] and
// output [B, T, N_q, D], lowered through the tiled general attention CUDA
// plugin (general_attention_plugin.h) without materializing [B, N_q, T, S]
// attention score matrices.
//
// Free of TensorRT and LiteRT graph types so every boundary and near-miss case
// runs as a CPU unit test.

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace litert::nvidia {

// Limits imposed by trtllm/general_attention.cu and CUDA 3D grid dims.
inline constexpr int64_t kSdpaMinDepth = 8;
inline constexpr int64_t kSdpaMaxDepth = 512;
inline constexpr int64_t kSdpaDepthMultiple = 8;
inline constexpr int64_t kSdpaRowBlock = 16;
inline constexpr int64_t kSdpaMaxGridDim = 65535;
inline constexpr int64_t kSdpaMaxKeys = int64_t{1} << 22;

struct ScaledDotProductAttentionFacts {
  int32_t num_inputs = 0;
  int32_t num_outputs = 0;
  bool q_float = false;
  bool k_float = false;
  bool v_float = false;
  bool out_float = false;
  std::vector<int64_t> q_dims;
  std::vector<int64_t> k_dims;
  std::vector<int64_t> v_dims;
  std::vector<int64_t> out_dims;
  bool has_scale = false;
  float scale = 0.0f;
  // True if any composite attribute other than "scale" is present.
  bool has_unsupported_attrs = false;
};

struct ScaledDotProductAttentionMatch {
  bool matched = false;
  int64_t batch = 0;
  int64_t q_tokens = 0;
  int64_t kv_tokens = 0;
  int64_t q_heads = 0;
  int64_t kv_heads = 0;
  int64_t group = 0;
  int64_t depth = 0;
  // Flattened general-attention dimensions:
  //   Q: [1, merged_kv_heads, merged_q_rows, depth]
  //   K: [1, merged_kv_heads, kv_tokens, depth]
  //   V: [1, merged_kv_heads, depth, kv_tokens]
  int32_t merged_kv_heads = 0;
  int32_t merged_q_rows = 0;
  float scale = 0.0f;
};

// Matches the unmasked 3-input float `odml.scaled_dot_product_attention` form
// supported by the tiled general attention kernel. Rejects masked (4-input)
// composites, unknown attributes (e.g. logit_cap or is_causal), non-positive
// or non-finite scales, head depths outside [8, 512] or not divisible by 8,
// and shapes that exceed kernel or CUDA grid bounds.
inline ScaledDotProductAttentionMatch MatchScaledDotProductAttention(
    const ScaledDotProductAttentionFacts& facts) {
  ScaledDotProductAttentionMatch none;
  if (facts.num_inputs != 3 || facts.num_outputs != 1 || !facts.q_float ||
      !facts.k_float || !facts.v_float || !facts.out_float ||
      facts.q_dims.size() != 4 || facts.k_dims.size() != 4 ||
      facts.v_dims.size() != 4 || facts.out_dims.size() != 4 ||
      !facts.has_scale || !(facts.scale > 0.0f) || !std::isfinite(facts.scale) ||
      facts.has_unsupported_attrs) {
    return none;
  }
  const int64_t batch = facts.q_dims[0];
  const int64_t q_tokens = facts.q_dims[1];
  const int64_t q_heads = facts.q_dims[2];
  const int64_t depth = facts.q_dims[3];
  const int64_t kv_tokens = facts.k_dims[1];
  const int64_t kv_heads = facts.k_dims[2];
  if (batch <= 0 || q_tokens <= 0 || q_heads <= 0 || kv_tokens <= 0 ||
      kv_heads <= 0 || depth <= 0) {
    return none;
  }
  if (facts.k_dims[0] != batch || facts.k_dims[3] != depth ||
      facts.v_dims != facts.k_dims || facts.out_dims != facts.q_dims) {
    return none;
  }
  if (q_heads < kv_heads || q_heads % kv_heads != 0) {
    return none;
  }
  const int64_t group = q_heads / kv_heads;
  if (depth < kSdpaMinDepth || depth > kSdpaMaxDepth ||
      depth % kSdpaDepthMultiple != 0 || kv_tokens > kSdpaMaxKeys) {
    return none;
  }
  // gridDim.y = batch * kv_heads <= 65535.
  if (batch > kSdpaMaxGridDim || kv_heads > kSdpaMaxGridDim ||
      batch > kSdpaMaxGridDim / kv_heads) {
    return none;
  }
  const int64_t merged_kv_heads = batch * kv_heads;
  // gridDim.z = ceil(group * q_tokens / 16) <= 65535.
  constexpr int64_t kMaxMergedRows = kSdpaMaxGridDim * kSdpaRowBlock;
  if (group > kMaxMergedRows || q_tokens > kMaxMergedRows ||
      group > kMaxMergedRows / q_tokens) {
    return none;
  }
  const int64_t merged_q_rows = group * q_tokens;
  // Keep total query rows (GeneralCombineKernel gridDim.x) within int32_t.
  if (merged_kv_heads >
      std::numeric_limits<int32_t>::max() / merged_q_rows) {
    return none;
  }

  ScaledDotProductAttentionMatch match;
  match.matched = true;
  match.batch = batch;
  match.q_tokens = q_tokens;
  match.kv_tokens = kv_tokens;
  match.q_heads = q_heads;
  match.kv_heads = kv_heads;
  match.group = group;
  match.depth = depth;
  match.merged_kv_heads = static_cast<int32_t>(merged_kv_heads);
  match.merged_q_rows = static_cast<int32_t>(merged_q_rows);
  match.scale = facts.scale;
  return match;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_SCALED_DOT_PRODUCT_ATTENTION_H_
