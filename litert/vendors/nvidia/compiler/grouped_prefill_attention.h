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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GROUPED_PREFILL_ATTENTION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GROUPED_PREFILL_ATTENTION_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace litert::nvidia {

// Pure host predicate recognizing grouped-query prefill attention over float
// (FP16-stored) KV caches at head depth 128, lowered onto the tiled depth-128
// prefill attention path of DecodeAttentionPlugin with zero-byte workspace.
inline constexpr int32_t kGroupedPrefillAttentionDepth = 128;
inline constexpr int32_t kGroupedPrefillMinRowsExclusive = 16;

enum class GroupedPrefillValueType {
  kFloat32,
  kFloat16,
  kBFloat16,
  kBool,
  kOther,
};

struct GroupedPrefillAttentionDesc {
  // Logical shapes declared in the graph:
  //   q:    [1, Hq, Q2, D]
  //   k:    [1, H,  S,  D]
  //   v:    [1, H,  D,  S] (transposed value cache)
  //   mask: [1, 1,  M,  S]
  //   out:  [1, Hq, Q2, D]
  std::array<int32_t, 4> q_dims = {};
  std::array<int32_t, 4> k_dims = {};
  std::array<int32_t, 4> v_dims = {};
  std::array<int32_t, 4> mask_dims = {};
  std::array<int32_t, 4> out_dims = {};
  GroupedPrefillValueType q_type = GroupedPrefillValueType::kOther;
  GroupedPrefillValueType k_type = GroupedPrefillValueType::kOther;
  GroupedPrefillValueType v_type = GroupedPrefillValueType::kOther;
  GroupedPrefillValueType mask_type = GroupedPrefillValueType::kOther;
  GroupedPrefillValueType out_type = GroupedPrefillValueType::kOther;
  bool caches_quantized = false;
  bool fp16_cache_storage = true;
};

struct GroupedPrefillAttentionMatch {
  int32_t heads = 0;      // H (KV heads)
  int32_t group = 0;      // Hq / H
  int32_t tokens = 0;     // Q2
  int32_t rows = 0;       // group * Q2 (query rows per KV head)
  int32_t mask_rows = 0;  // M
  int32_t depth = 0;      // D (128)
  int32_t seq = 0;        // S (cache length)
};

inline bool IsGroupedPrefillFloatLike(GroupedPrefillValueType type) {
  return type == GroupedPrefillValueType::kFloat32 ||
         type == GroupedPrefillValueType::kFloat16 ||
         type == GroupedPrefillValueType::kBFloat16;
}

inline bool IsGroupedPrefillFp16StoredCache(GroupedPrefillValueType type,
                                            bool fp16_cache_storage) {
  return type == GroupedPrefillValueType::kFloat16 ||
         (type == GroupedPrefillValueType::kFloat32 && fp16_cache_storage);
}

inline std::optional<GroupedPrefillAttentionMatch> MatchGroupedPrefillAttention(
    const GroupedPrefillAttentionDesc& desc) {
  if (desc.caches_quantized || !IsGroupedPrefillFloatLike(desc.q_type) ||
      !IsGroupedPrefillFloatLike(desc.out_type) ||
      !IsGroupedPrefillFp16StoredCache(desc.k_type, desc.fp16_cache_storage) ||
      !IsGroupedPrefillFp16StoredCache(desc.v_type, desc.fp16_cache_storage) ||
      desc.mask_type != GroupedPrefillValueType::kBool) {
    return std::nullopt;
  }

  for (const auto* dims : {&desc.q_dims, &desc.k_dims, &desc.v_dims,
                           &desc.mask_dims, &desc.out_dims}) {
    for (int32_t d : *dims) {
      if (d <= 0) {
        return std::nullopt;
      }
    }
  }

  const auto& q = desc.q_dims;
  const auto& k = desc.k_dims;
  const auto& v = desc.v_dims;
  const auto& mask = desc.mask_dims;
  const auto& out = desc.out_dims;

  if (q[0] != 1 || k[0] != 1 || v[0] != 1 || mask[0] != 1 || mask[1] != 1 ||
      out != q) {
    return std::nullopt;
  }
  if (q[1] % k[1] != 0 || k[3] != q[3] || v[1] != k[1] || v[2] != k[3] ||
      v[3] != k[2] || mask[3] != k[2]) {
    return std::nullopt;
  }

  const int32_t heads = k[1];
  const int32_t group = q[1] / heads;
  const int32_t tokens = q[2];
  const int32_t depth = q[3];
  const int32_t seq = k[2];
  const int32_t mask_rows = mask[2];

  if (depth != kGroupedPrefillAttentionDepth) {
    return std::nullopt;
  }
  if (tokens > std::numeric_limits<int32_t>::max() / group) {
    return std::nullopt;
  }
  const int32_t rows = group * tokens;
  // Decode (<= 16 rows per KV head) keeps its existing decode-kernel path.
  if (rows <= kGroupedPrefillMinRowsExclusive) {
    return std::nullopt;
  }
  if (rows % mask_rows != 0) {
    return std::nullopt;
  }
  // When q is ungrouped ([1, H * group, T, D]), reshaping to [1, H, group * T,
  // D] places token t of group g at row g * T + t. The tiled prefill kernel
  // indexes mask row (row % mask_rows), which aligns across groups only when
  // mask_rows is 1 (broadcast) or T.
  if (group > 1 && mask_rows != 1 && mask_rows != tokens) {
    return std::nullopt;
  }

  return GroupedPrefillAttentionMatch{heads,     group, tokens, rows,
                                      mask_rows, depth, seq};
}

// Pure host predicate deciding whether a matched depth-128 grouped prefill
// attention op can bound its key scan to the active prefix of a linear KV
// cache using `odml.sdpa_transposed`'s int32 [1, 1, 1, 7] params tensor.
// Ring caches are excluded because slot != position once the ring wraps.
struct GroupedPrefillKeyBoundDesc {
  bool has_grouped_prefill_match = false;
  bool has_linear_cache_update = false;
  bool has_int32_params = false;
  int32_t mask_rows = 0;
  int32_t seq = 0;
};

inline bool ShouldBoundGroupedPrefillKeys(
    const GroupedPrefillKeyBoundDesc& desc) {
  return desc.has_grouped_prefill_match && desc.has_linear_cache_update &&
         desc.has_int32_params && desc.mask_rows > 0 && desc.seq > 0;
}

// Computes the per-row INT32 position vector [mask_rows] passed with
// `window = seq` to tiled depth-128 prefill attention over a linear cache of
// capacity `seq`. Mirrors the TensorRT layer chain in
// `BuildBoundedPrefillPositions` (`float_prefill_attention_lowering.inc`):
//
// - `active_valid = (params[2] > 0) && (params[2] <= seq)`.
// - `active = active_valid ? params[2] : seq`, `bound_pos = active - 1`.
//   Because `window = seq` and `0 <= bound_pos < seq`, the kernel scans only
//   keys `[0, active)` and keeps every key `j < active` that the bool mask
//   keeps — valid for causal, bidirectional, and vision-bidirectional masks
//   alike, since no slot `>= active` holds a populated key.
// - When `active_valid && params[0] >= 0 && params[1] > params[0] &&
//   params[1] == params[2]`, rows `t >= params[1] - params[0]` are guaranteed
//   padding rows of a partial chunk and receive position `-1`, so all-padded
//   CTAs scan zero key tiles and emit 0.0. Otherwise no row is marked padded.
inline std::vector<int32_t> ComputeBoundedPrefillPositions(
    const std::array<int32_t, 7>& params, int32_t mask_rows, int32_t seq) {
  if (mask_rows <= 0 || seq <= 0) {
    return {};
  }
  const int32_t p0 = params[0];
  const int32_t p1 = params[1];
  const int32_t p2 = params[2];
  const bool active_valid = (p2 > 0) && (p2 <= seq);
  const int32_t active = active_valid ? p2 : seq;
  const int32_t bound_pos = active - 1;
  const bool has_pad_bound = active_valid && p0 >= 0 && p1 > p0 && p1 == p2;
  const int32_t valid_rows = has_pad_bound ? (p1 - p0) : mask_rows;
  std::vector<int32_t> positions(static_cast<size_t>(mask_rows), -1);
  for (int32_t t = 0; t < mask_rows; ++t) {
    positions[static_cast<size_t>(t)] = t < valid_rows ? bound_pos : -1;
  }
  return positions;
}

// Thresholds for encoding a 4D BOOL attention mask input [1, 1, rows, cols]
// as a compact INT32 [rows + 1, 2] interval-bounds table when every live
// consumer in the subgraph is a tiled depth-128 prefill attention block.
inline constexpr int32_t kBoundsMaskMinRows = 2;
inline constexpr int32_t kBoundsMaskMinCols = 4096;
inline constexpr uint64_t kBoundsMaskMinBytes = uint64_t{4} << 20;

struct BoundsMaskInputDesc {
  bool enabled = true;
  bool is_bool = false;
  bool is_excluded = false;
  int32_t rank = 0;
  std::array<int64_t, 4> dims = {};
  size_t live_prefill_bias_consumers = 0;
  size_t other_live_consumers = 0;
};

inline bool ShouldUseBoundsMaskInput(const BoundsMaskInputDesc& desc) {
  if (!desc.enabled || !desc.is_bool || desc.is_excluded || desc.rank != 4 ||
      desc.live_prefill_bias_consumers == 0 || desc.other_live_consumers != 0) {
    return false;
  }
  if (desc.dims[0] != 1 || desc.dims[1] != 1 ||
      desc.dims[2] < kBoundsMaskMinRows ||
      desc.dims[2] >= std::numeric_limits<int32_t>::max() ||
      desc.dims[3] < kBoundsMaskMinCols ||
      desc.dims[3] > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  const uint64_t rows = static_cast<uint64_t>(desc.dims[2]);
  const uint64_t cols = static_cast<uint64_t>(desc.dims[3]);
  return rows * cols >= kBoundsMaskMinBytes;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GROUPED_PREFILL_ATTENTION_H_
