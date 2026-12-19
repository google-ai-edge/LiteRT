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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DECODE_ATTENTION_TC128_POLICY_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DECODE_ATTENTION_TC128_POLICY_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace litert::nvidia {

// Geometry and tiling constants for the SM80+ tensor-core depth-128 streaming
// decode attention kernel (decode_attention_tc128.cu). Host-only header with
// zero CUDA dependency so compiler matchers, workspace sizing, and CPU unit
// tests share exact arithmetic with the CUDA launch path.
inline constexpr int32_t kDecodeAttentionTc128Rows = 16;
inline constexpr int32_t kDecodeAttentionTc128Depth = 128;
inline constexpr int32_t kDecodeAttentionTc128Tile = 64;
inline constexpr int32_t kDecodeAttentionTc128MaxSegments = 64;
inline constexpr int32_t kDecodeAttentionTc128MaxSplits = 256;
inline constexpr int32_t kDecodeAttentionTc128MaxTotalSplits = 512;
inline constexpr size_t kDecodeAttentionTc128WorkspaceAlign = 256;

inline constexpr size_t DecodeAttentionTc128AlignUp(size_t bytes) {
  return ((bytes + kDecodeAttentionTc128WorkspaceAlign - 1) /
          kDecodeAttentionTc128WorkspaceAlign) *
         kDecodeAttentionTc128WorkspaceAlign;
}

// Strict shape predicate for the depth-128 wide-GQA tensor-core decode kernel:
// single-token decode with exactly 16 query rows per KV head, head depth 128,
// and either a broadcast mask (mask_rows == 1) or per-row mask (mask_rows ==
// 16). Leaves depth-256, depth-512, narrow-GQA (rows != 16), and multi-token
// prefill shapes untouched.
inline constexpr bool DecodeAttentionTc128Supports(int32_t heads, int32_t rows,
                                                   int32_t mask_rows,
                                                   int32_t depth) {
  return heads >= 1 && rows == kDecodeAttentionTc128Rows &&
         depth == kDecodeAttentionTc128Depth &&
         (mask_rows == 1 || mask_rows == kDecodeAttentionTc128Rows);
}

// Number of mask-summary segments per mask row (128 total blocks across rows,
// clamped to [1, kDecodeAttentionTc128MaxSegments]).
inline constexpr int32_t DecodeAttentionTc128SegmentCount(int32_t mask_rows) {
  if (mask_rows <= 0) return 0;
  const int32_t wanted = 128 / mask_rows;
  if (wanted < 1) return 1;
  return wanted > kDecodeAttentionTc128MaxSegments
             ? kDecodeAttentionTc128MaxSegments
             : wanted;
}

inline constexpr size_t DecodeAttentionTc128SummaryBytes(int32_t mask_rows) {
  if (mask_rows <= 0) return 0;
  const size_t bytes = static_cast<size_t>(mask_rows) *
                       static_cast<size_t>(
                           DecodeAttentionTc128SegmentCount(mask_rows)) *
                       2 * sizeof(int32_t);
  return DecodeAttentionTc128AlignUp(bytes);
}

// Split-K count per KV head: bounded both by ceil(seq / 64) tiles and by a
// global total-split cap (512 blocks across all KV heads, max 256 per head),
// keeping workspace <= 4.07 MiB regardless of context length or head count.
inline constexpr int32_t DecodeAttentionTc128MaxSplits(int32_t heads,
                                                       int32_t seq) {
  if (heads <= 0 || seq <= 0) return 0;
  const int64_t tiles =
      (static_cast<int64_t>(seq) + kDecodeAttentionTc128Tile - 1) /
      kDecodeAttentionTc128Tile;
  const int64_t total_per_head =
      kDecodeAttentionTc128MaxTotalSplits / static_cast<int64_t>(heads);
  const int64_t per_head_cap = std::max<int64_t>(
      1, std::min<int64_t>(kDecodeAttentionTc128MaxSplits, total_per_head));
  return static_cast<int32_t>(std::min<int64_t>(tiles, per_head_cap));
}

// Workspace layout (each region 256-byte aligned):
//   [0] mask summary: mask_rows * segments * 2 * int32
//   [1] partial accumulators (when splits > 1):
//       heads * splits * 16 * 128 * float
//   [2] partial row maxima (when splits > 1): heads * splits * 16 * float
//   [3] partial row sums (when splits > 1): heads * splits * 16 * float
inline constexpr size_t DecodeAttentionTc128WorkspaceBytes(int32_t heads,
                                                           int32_t rows,
                                                           int32_t mask_rows,
                                                           int32_t seq,
                                                           int32_t depth) {
  if (!DecodeAttentionTc128Supports(heads, rows, mask_rows, depth) ||
      seq <= 0) {
    return 0;
  }
  const size_t summary = DecodeAttentionTc128SummaryBytes(mask_rows);
  const int32_t splits = DecodeAttentionTc128MaxSplits(heads, seq);
  if (splits <= 1) {
    return summary;
  }
  const size_t parts =
      static_cast<size_t>(heads) * static_cast<size_t>(splits);
  const size_t acc_bytes = DecodeAttentionTc128AlignUp(
      parts * static_cast<size_t>(rows) * static_cast<size_t>(depth) *
      sizeof(float));
  const size_t stat_bytes = DecodeAttentionTc128AlignUp(
      parts * static_cast<size_t>(rows) * sizeof(float));
  return summary + acc_bytes + 2 * stat_bytes;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DECODE_ATTENTION_TC128_POLICY_H_
