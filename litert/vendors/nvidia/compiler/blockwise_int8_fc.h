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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_BLOCKWISE_INT8_FC_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_BLOCKWISE_INT8_FC_H_

// Symmetric blockwise INT8 weights of a FULLY_CONNECTED op (no zero points):
//   w[r, c] = float(q[r, c]) * s[r, c / block]
// with constant signed INT8 weights [rows, columns] and constant FLOAT16 or
// FLOAT32 block scales [rows, columns / block].
//
// TensorRT's blockwise IDequantizeLayer does not accept INT8 weights, so these
// weights are folded on the host into a constant of the engine's float compute
// type (BF16, FP16, or FP32) and lowered through a dense MatrixMultiply.
//
// Pure host header (no TensorRT or LiteRT graph types) so every boundary case
// and numeric check runs as a CPU unit test.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "absl/types/span.h"  // from @com_google_absl  // from @com_google_absl
#include "litert/vendors/nvidia/compiler/diffusion_lowering.h"

namespace litert::nvidia {

// Element type of a blockwise INT8 scales tensor.
enum class BlockwiseInt8ScaleType {
  kOther,
  kFloat16,
  kFloat32,
};

// Target float element type for host-folded blockwise INT8 weights.
enum class BlockwiseInt8TargetType {
  kFloat32,
  kFloat16,
  kBFloat16,
};

// Plain-value description of a FULLY_CONNECTED weight tensor for
// MatchBlockwiseInt8Fc.
struct BlockwiseInt8FcFacts {
  bool int8 = false;
  bool constant = false;
  bool blockwise = false;
  std::vector<int64_t> dims;
  uint64_t weight_bytes = 0;
  // Stated block size along the input dimension, or 0 to infer from scales.
  int64_t block_size = 0;
  bool has_scales = false;
  bool scales_constant = false;
  BlockwiseInt8ScaleType scales_type = BlockwiseInt8ScaleType::kOther;
  std::vector<int64_t> scales_dims;
  uint64_t scales_bytes = 0;
  // Symmetric blockwise INT8 weights carry no zero-point tensor.
  bool has_zero_points = false;
};

struct BlockwiseInt8FcMatch {
  bool matched = false;
  int64_t rows = 0;
  int64_t columns = 0;
  int64_t block = 0;
};

// Maximum positive scale for which 128 * scale stays strictly representable as
// a finite value in `target_type`.
inline float BlockwiseInt8MaxScale(BlockwiseInt8TargetType target_type) {
  if (target_type == BlockwiseInt8TargetType::kFloat16) {
    // 128 * 511.75 == 65504.0 (largest finite IEEE binary16 value).
    return 511.75f;
  }
  // 128 * 2^120 == 2^127, strictly below both FP32 and BF16 overflow.
  return std::ldexp(1.0f, 120);
}

// IEEE-754 round-to-nearest-even conversion from FP32 to BF16 bits.
inline uint16_t FloatToBf16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
    // Preserve NaN as a quiet NaN; never turn a signaling NaN into infinity.
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float Bf16BitsToFloat(uint16_t bits) {
  const uint32_t f32_bits = static_cast<uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &f32_bits, sizeof(value));
  return value;
}

// Matches constant rank-2 symmetric blockwise INT8 weights [rows, columns] with
// constant FLOAT16 or FLOAT32 scales [rows, columns / block] and no zero
// points. Rows and columns are capped at INT32_MAX so byte counts cannot wrap.
inline BlockwiseInt8FcMatch MatchBlockwiseInt8Fc(
    const BlockwiseInt8FcFacts& facts) {
  BlockwiseInt8FcMatch none;
  if (!facts.int8 || !facts.constant || !facts.blockwise ||
      facts.dims.size() != 2 || !facts.has_scales || !facts.scales_constant ||
      facts.scales_dims.size() != 2 || facts.block_size < 0 ||
      facts.has_zero_points) {
    return none;
  }
  const int64_t scale_width =
      facts.scales_type == BlockwiseInt8ScaleType::kFloat16   ? 2
      : facts.scales_type == BlockwiseInt8ScaleType::kFloat32 ? 4
                                                              : 0;
  const int64_t rows = facts.dims[0];
  const int64_t columns = facts.dims[1];
  const int64_t scales_per_row = facts.scales_dims[1];
  const int64_t max_dim = std::numeric_limits<int32_t>::max();
  if (scale_width == 0 || rows <= 0 || columns <= 0 || rows > max_dim ||
      columns > max_dim || scales_per_row <= 0 ||
      facts.scales_dims[0] != rows) {
    return none;
  }
  int64_t block = 0;
  if (facts.block_size > 0) {
    block = facts.block_size;
  } else if (columns % scales_per_row == 0) {
    block = columns / scales_per_row;
  } else {
    return none;
  }
  if (block <= 0 || columns % block != 0 || columns / block != scales_per_row) {
    return none;
  }
  const uint64_t urows = static_cast<uint64_t>(rows);
  const uint64_t ucols = static_cast<uint64_t>(columns);
  const uint64_t scale_count = urows * static_cast<uint64_t>(scales_per_row);
  if (facts.weight_bytes != urows * ucols ||
      facts.scales_bytes != scale_count * static_cast<uint64_t>(scale_width)) {
    return none;
  }
  BlockwiseInt8FcMatch match;
  match.matched = true;
  match.rows = rows;
  match.columns = columns;
  match.block = block;
  return match;
}

inline bool BlockwiseInt8ScaleValueIsUsable(
    float scale, BlockwiseInt8TargetType target_type) {
  if (!(scale > 0.0f) || !std::isfinite(scale)) {
    return false;
  }
  const float max_scale = BlockwiseInt8MaxScale(target_type);
  return target_type == BlockwiseInt8TargetType::kFloat16 ? scale <= max_scale
                                                          : scale < max_scale;
}

// True iff `bytes` holds at least one scale of `scale_type` and every scale is
// strictly positive, finite, and keeps 128 * scale finite in `target_type`.
inline bool BlockwiseInt8ScalesAreUsable(absl::Span<const uint8_t> bytes,
                                         BlockwiseInt8ScaleType scale_type,
                                         BlockwiseInt8TargetType target_type) {
  if (bytes.empty()) {
    return false;
  }
  if (scale_type == BlockwiseInt8ScaleType::kFloat16) {
    if (bytes.size() % sizeof(uint16_t) != 0) {
      return false;
    }
    for (size_t i = 0; i < bytes.size(); i += sizeof(uint16_t)) {
      uint16_t bits = 0;
      std::memcpy(&bits, bytes.data() + i, sizeof(bits));
      if ((bits & 0x8000u) != 0 || bits == 0 || (bits & 0x7C00u) == 0x7C00u) {
        return false;
      }
      if (!BlockwiseInt8ScaleValueIsUsable(HalfBitsToFloat(bits),
                                           target_type)) {
        return false;
      }
    }
    return true;
  }
  if (scale_type == BlockwiseInt8ScaleType::kFloat32) {
    if (bytes.size() % sizeof(float) != 0) {
      return false;
    }
    for (size_t i = 0; i < bytes.size(); i += sizeof(float)) {
      float value = 0.0f;
      std::memcpy(&value, bytes.data() + i, sizeof(value));
      if (!BlockwiseInt8ScaleValueIsUsable(value, target_type)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

// Folds signed INT8 weights [rows, columns] with block scales
// [rows, columns / block] into `target_type` bytes in `out`:
//   out[r, c] = cast<target_type>(float(int8(weights[r, c])) * s[r, c / block])
// Returns false with `out` cleared on any invalid shape, byte count, overflow,
// or unusable scale.
inline bool FoldBlockwiseInt8Weights(absl::Span<const uint8_t> weights,
                                     const BlockwiseInt8FcMatch& match,
                                     absl::Span<const uint8_t> scale_bytes,
                                     BlockwiseInt8ScaleType scale_type,
                                     BlockwiseInt8TargetType target_type,
                                     std::vector<uint8_t>& out) {
  out.clear();
  const int64_t max_dim = std::numeric_limits<int32_t>::max();
  if (!match.matched || match.rows <= 0 || match.columns <= 0 ||
      match.rows > max_dim || match.columns > max_dim || match.block <= 0 ||
      match.columns % match.block != 0) {
    return false;
  }
  const size_t scale_width =
      scale_type == BlockwiseInt8ScaleType::kFloat16   ? sizeof(uint16_t)
      : scale_type == BlockwiseInt8ScaleType::kFloat32 ? sizeof(float)
                                                       : 0;
  if (scale_width == 0) {
    return false;
  }
  const uint64_t num_elements =
      static_cast<uint64_t>(match.rows) * static_cast<uint64_t>(match.columns);
  const uint64_t blocks_per_row = static_cast<uint64_t>(match.columns) /
                                  static_cast<uint64_t>(match.block);
  const uint64_t num_scales =
      static_cast<uint64_t>(match.rows) * blocks_per_row;
  if (weights.size() != num_elements ||
      scale_bytes.size() != num_scales * scale_width) {
    return false;
  }
  const size_t elem_bytes = target_type == BlockwiseInt8TargetType::kFloat32
                                ? sizeof(float)
                                : sizeof(uint16_t);
  if (num_elements > out.max_size() / elem_bytes) {
    return false;
  }
  const size_t total_bytes = static_cast<size_t>(num_elements) * elem_bytes;
  out.resize(total_bytes);

  const int8_t* src = reinterpret_cast<const int8_t*>(weights.data());
  const size_t cols = static_cast<size_t>(match.columns);
  const size_t blk_size = static_cast<size_t>(match.block);
  const size_t bpr = static_cast<size_t>(blocks_per_row);
  for (int64_t r = 0; r < match.rows; ++r) {
    const size_t row_base = static_cast<size_t>(r) * cols;
    const size_t scale_row_base = static_cast<size_t>(r) * bpr;
    for (size_t b = 0; b < bpr; ++b) {
      const size_t scale_idx = scale_row_base + b;
      float scale = 0.0f;
      if (scale_type == BlockwiseInt8ScaleType::kFloat16) {
        uint16_t bits = 0;
        std::memcpy(&bits, scale_bytes.data() + scale_idx * sizeof(uint16_t),
                    sizeof(bits));
        if ((bits & 0x8000u) != 0 || bits == 0 || (bits & 0x7C00u) == 0x7C00u) {
          out.clear();
          return false;
        }
        scale = HalfBitsToFloat(bits);
      } else {
        std::memcpy(&scale, scale_bytes.data() + scale_idx * sizeof(float),
                    sizeof(scale));
      }
      if (!BlockwiseInt8ScaleValueIsUsable(scale, target_type)) {
        out.clear();
        return false;
      }
      const size_t blk_base = row_base + b * blk_size;
      for (size_t j = 0; j < blk_size; ++j) {
        const size_t idx = blk_base + j;
        const float value = static_cast<float>(src[idx]) * scale;
        if (!std::isfinite(value)) {
          out.clear();
          return false;
        }
        if (target_type == BlockwiseInt8TargetType::kFloat32) {
          std::memcpy(out.data() + idx * sizeof(float), &value, sizeof(value));
        } else if (target_type == BlockwiseInt8TargetType::kBFloat16) {
          const uint16_t bf16 = FloatToBf16Bits(value);
          std::memcpy(out.data() + idx * sizeof(uint16_t), &bf16, sizeof(bf16));
        } else {
          if (std::fabs(value) > 65504.0f) {
            out.clear();
            return false;
          }
          const uint16_t fp16 = FloatToHalfBits(value);
          std::memcpy(out.data() + idx * sizeof(uint16_t), &fp16, sizeof(fp16));
        }
      }
    }
  }
  return true;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_BLOCKWISE_INT8_FC_H_
