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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_BLOCKWISE_FC_WEIGHTS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_BLOCKWISE_FC_WEIGHTS_H_

// The blockwise INT4 weights of a FULLY_CONNECTED op that the CUDA GEMV and
// GEMM take, and the constants derived from them.
//
// The kernels read rows of INT4 values with one FP16 scale per block of 32
// input columns and no zero points (trtllm/int4_block_gemv.h). A model may
// also state one scale per wider block, a multiple of 32 columns, and a
// FLOAT32 zero point per block: w[r, c] = s[r, b] * (q[r, c] - z[r, b]) with
// b = c / block. Such weights are the kernels' weights plus derived constants:
//
//   y[r] = sum_c s[r, c / block] * q[r, c] * x[c]      (the kernels, with every
//                                                       scale repeated over the
//                                                       blocks of 32 it covers)
//        + sum_b M[r, b] * xsum[b]                     (M = -(s * z), xsum[b]
//                                                       the sum of x over
//                                                       block b)
//
// No TensorRT or LiteRT graph types: the graph builder fills the facts and
// maps the results to layers, and the tests of this header need neither
// TensorRT nor a GPU.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "absl/types/span.h"  // from @com_google_absl  // from @com_google_absl
#include "litert/vendors/nvidia/compiler/diffusion_lowering.h"

namespace litert::nvidia {

// The input columns that share a scale in the kernels.
inline constexpr int64_t kBlockwiseFcKernelBlock = 32;

// The element type of a scales or zero points tensor.
enum class BlockwiseFcParamType {
  kOther,
  kFloat16,
  kFloat32,
};

// What MatchBlockwiseFc needs to know of the weights of a FULLY_CONNECTED op.
struct BlockwiseFcFacts {
  // The weights: a constant of INT4 with blockwise quantization, their shape
  // and the bytes of their buffer.
  bool int4 = false;
  bool constant = false;
  bool blockwise = false;
  std::vector<int64_t> dims;
  uint64_t weight_bytes = 0;
  // The block size the model states, 0 when it states none.
  int64_t block_size = 0;
  // The scales tensor.
  bool has_scales = false;
  bool scales_constant = false;
  BlockwiseFcParamType scales_type = BlockwiseFcParamType::kOther;
  std::vector<int64_t> scales_dims;
  uint64_t scales_bytes = 0;
  // The zero points tensor, if the model has one.
  bool has_zero_points = false;
  bool zero_points_constant = false;
  BlockwiseFcParamType zero_points_type = BlockwiseFcParamType::kOther;
  std::vector<int64_t> zero_points_dims;
  uint64_t zero_points_bytes = 0;
};

enum class BlockwiseFcForm {
  // Not weights the kernels take.
  kNone,
  // One scale per 32 columns and no zero points tensor: what the kernels read
  // as the model stores it.
  kKernel,
  // A wider block, a zero points tensor, or both: the kernels with derived
  // constants (ExpandBlockScales, BuildZeroPointTerm).
  kDerived,
};

struct BlockwiseFcMatch {
  BlockwiseFcForm form = BlockwiseFcForm::kNone;
  int64_t rows = 0;     // Output channels.
  int64_t columns = 0;  // Input dims.
  int64_t block = 0;    // Input dims that share a scale, within a row.
  // The kernels' blocks one scale covers: block / 32.
  int64_t scale_repeat = 0;
  // The model has a zero points tensor. Its values are the caller's to check
  // (ClassifyBlockwiseFcZeroPoints).
  bool has_zero_points = false;
};

// The form of the weights. Taken: constant INT4 weights [rows, columns] with
// blockwise quantization, packed two values per byte; constant FLOAT16 or
// FLOAT32 scales [rows, columns / block]; and either no zero points or
// constant FLOAT32 zero points of the shape of the scales. The block is the
// one the model states, else the one the shape of the scales implies; it is a
// multiple of 32 that divides the columns. Rows and columns fit an int32, as
// tensor dims do, so the byte counts cannot wrap. The values of the scales
// are the caller's to check (BlockwiseFcScalesAreUsable).
inline BlockwiseFcMatch MatchBlockwiseFc(const BlockwiseFcFacts& facts) {
  BlockwiseFcMatch none;
  if (!facts.int4 || !facts.constant || !facts.blockwise ||
      facts.dims.size() != 2 || !facts.has_scales || !facts.scales_constant ||
      facts.scales_dims.size() != 2 || facts.block_size < 0) {
    return none;
  }
  const int64_t width = facts.scales_type == BlockwiseFcParamType::kFloat16 ? 2
                        : facts.scales_type == BlockwiseFcParamType::kFloat32
                            ? 4
                            : 0;
  BlockwiseFcMatch match;
  match.rows = facts.dims[0];
  match.columns = facts.dims[1];
  const int64_t scales_per_row = facts.scales_dims[1];
  const int64_t max_dim = std::numeric_limits<int32_t>::max();
  if (width == 0 || match.rows <= 0 || match.columns <= 0 ||
      match.rows > max_dim || match.columns > max_dim || scales_per_row <= 0 ||
      facts.scales_dims[0] != match.rows) {
    return none;
  }
  if (facts.block_size > 0) {
    match.block = facts.block_size;
  } else if (match.columns % scales_per_row == 0) {
    match.block = match.columns / scales_per_row;
  } else {
    return none;
  }
  if (match.block % kBlockwiseFcKernelBlock != 0 ||
      match.columns % match.block != 0 ||
      match.columns / match.block != scales_per_row) {
    return none;
  }
  const uint64_t rows = static_cast<uint64_t>(match.rows);
  const uint64_t count = rows * static_cast<uint64_t>(scales_per_row);
  if (facts.weight_bytes != rows * static_cast<uint64_t>(match.columns) / 2 ||
      facts.scales_bytes != count * static_cast<uint64_t>(width)) {
    return none;
  }
  if (facts.has_zero_points &&
      (!facts.zero_points_constant ||
       facts.zero_points_type != BlockwiseFcParamType::kFloat32 ||
       facts.zero_points_dims != facts.scales_dims ||
       facts.zero_points_bytes != count * sizeof(float))) {
    return none;
  }
  match.scale_repeat = match.block / kBlockwiseFcKernelBlock;
  match.has_zero_points = facts.has_zero_points;
  match.form = match.scale_repeat == 1 && !match.has_zero_points
                   ? BlockwiseFcForm::kKernel
                   : BlockwiseFcForm::kDerived;
  return match;
}

// Whether every scale in `bytes` (FLOAT16 or FLOAT32 values) reaches the
// kernels as a finite positive FP16 value: a FLOAT16 scale as it is, a FLOAT32
// one after the compiler's conversion to FP16, which takes the values below
// the smallest FP16 value, 2^-24, to zero and those from 65520 to infinity.
inline bool BlockwiseFcScalesAreUsable(absl::Span<const uint8_t> bytes,
                                       BlockwiseFcParamType type) {
  if (bytes.empty()) {
    return false;
  }
  if (type == BlockwiseFcParamType::kFloat16) {
    if (bytes.size() % sizeof(uint16_t) != 0) {
      return false;
    }
    for (size_t i = 0; i < bytes.size(); i += sizeof(uint16_t)) {
      uint16_t bits;
      std::memcpy(&bits, bytes.data() + i, sizeof(bits));
      // Positive, not zero, and neither infinity nor NaN.
      if ((bits & 0x8000u) != 0 || bits == 0 || (bits & 0x7C00u) == 0x7C00u) {
        return false;
      }
    }
    return true;
  }
  if (type == BlockwiseFcParamType::kFloat32) {
    if (bytes.size() % sizeof(float) != 0) {
      return false;
    }
    const float smallest = std::ldexp(1.0f, -24);
    for (size_t i = 0; i < bytes.size(); i += sizeof(float)) {
      float value;
      std::memcpy(&value, bytes.data() + i, sizeof(value));
      if (!(value >= smallest) || !(value < 65520.0f)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

enum class BlockwiseFcZeroPoints {
  // Not FLOAT32 values, or one of them is not finite or is too large for
  // its term (BlockwiseFcZeroPointLimit).
  kInvalid,
  // Every zero point is 0: the weights are the same without them.
  kAllZero,
  kNonZero,
};

// The magnitude a zero point stays below, 2^111: a usable scale is below
// 2^16, so scale * zero_point is below 2^127 and the zero point term is finite
// in FP32 whatever the scales are.
inline float BlockwiseFcZeroPointLimit() { return std::ldexp(1.0f, 111); }

// The FLOAT32 zero points in `bytes`.
inline BlockwiseFcZeroPoints ClassifyBlockwiseFcZeroPoints(
    absl::Span<const uint8_t> bytes) {
  if (bytes.empty() || bytes.size() % sizeof(float) != 0) {
    return BlockwiseFcZeroPoints::kInvalid;
  }
  const float limit = BlockwiseFcZeroPointLimit();
  bool all_zero = true;
  for (size_t i = 0; i < bytes.size(); i += sizeof(float)) {
    float value;
    std::memcpy(&value, bytes.data() + i, sizeof(value));
    // False for NaN and the infinities too.
    if (!(std::abs(value) < limit)) {
      return BlockwiseFcZeroPoints::kInvalid;
    }
    all_zero = all_zero && value == 0.0f;
  }
  return all_zero ? BlockwiseFcZeroPoints::kAllZero
                  : BlockwiseFcZeroPoints::kNonZero;
}

// Appends to `expanded` the FP16 scales in `scales` with each one repeated
// `repeat` times in place: the scales [rows, columns / (32 * repeat)] of a
// row-major tensor become the kernels' [rows, columns / 32]. False, with
// nothing appended, unless `scales` holds whole FP16 values, `repeat` is
// positive and the result has a size.
inline bool ExpandBlockScales(absl::Span<const uint8_t> scales, int64_t repeat,
                              std::vector<uint8_t>& expanded) {
  if (repeat <= 0 || scales.size() % sizeof(uint16_t) != 0) {
    return false;
  }
  // Some standard libraries report SIZE_MAX as vector::max_size(). No object
  // is larger than PTRDIFF_MAX, so a size past it must not reach reserve().
  const size_t max_size = std::min(
      expanded.max_size(),
      static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max()));
  if (!scales.empty() &&
      (expanded.size() > max_size ||
       static_cast<uint64_t>(repeat) >
           static_cast<uint64_t>((max_size - expanded.size()) /
                                 scales.size()))) {
    return false;
  }
  expanded.reserve(expanded.size() +
                   scales.size() * static_cast<size_t>(repeat));
  for (size_t i = 0; i < scales.size(); i += sizeof(uint16_t)) {
    for (int64_t n = 0; n < repeat; ++n) {
      expanded.push_back(scales[i]);
      expanded.push_back(scales[i + 1]);
    }
  }
  return true;
}

// The zero point term M = -(s * z) of the header comment, in FP32 and in the
// layout of the scales, from the FP16 scales the kernels read and the FLOAT32
// zero points. Empty unless both hold the same number of values and every
// value of the term is finite (as it is for usable scales and zero points
// that ClassifyBlockwiseFcZeroPoints takes).
inline std::vector<float> BuildZeroPointTerm(
    absl::Span<const uint8_t> scales, absl::Span<const uint8_t> zero_points) {
  std::vector<float> term;
  if (scales.empty() || scales.size() % sizeof(uint16_t) != 0 ||
      zero_points.size() % sizeof(float) != 0 ||
      scales.size() / sizeof(uint16_t) != zero_points.size() / sizeof(float)) {
    return term;
  }
  const size_t count = scales.size() / sizeof(uint16_t);
  term.resize(count);
  for (size_t i = 0; i < count; ++i) {
    uint16_t bits;
    std::memcpy(&bits, scales.data() + i * sizeof(bits), sizeof(bits));
    float zero_point;
    std::memcpy(&zero_point, zero_points.data() + i * sizeof(zero_point),
                sizeof(zero_point));
    term[i] = -(HalfBitsToFloat(bits) * zero_point);
    if (!std::isfinite(term[i])) {
      return std::vector<float>();
    }
  }
  return term;
}

// Which lowering handles a blockwise INT4 fully connected op of a derived form
// (scale block wider than 32 or non-zero FP32 zero points).
enum class DerivedBlockwiseFcRoute {
  // Not a derived blockwise INT4 form, or declined by partition policy.
  kNone,
  // Native wide-block / zero-point CUDA GEMV or GEMM plugin launch.
  kNativePlugin,
  // Two-term standalone lowering (expanded block-32 scales + FP32 zero-point
  // correction layers), kept for FP32-logits owners and shapes the native
  // wide kernels decline.
  kStandaloneFallback,
};

struct DerivedBlockwiseFcRoutingInputs {
  BlockwiseFcForm form = BlockwiseFcForm::kNone;
  bool diffusion_policy = false;
  bool has_fp32_logits_plan = false;
  bool native_kernel_supported = false;
};

inline DerivedBlockwiseFcRoute RouteDerivedBlockwiseFc(
    const DerivedBlockwiseFcRoutingInputs& in) {
  if (in.form != BlockwiseFcForm::kDerived || in.diffusion_policy) {
    return DerivedBlockwiseFcRoute::kNone;
  }
  if (in.has_fp32_logits_plan || !in.native_kernel_supported) {
    return DerivedBlockwiseFcRoute::kStandaloneFallback;
  }
  return DerivedBlockwiseFcRoute::kNativePlugin;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_BLOCKWISE_FC_WEIGHTS_H_
