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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_INPUT_ROTATION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_INPUT_ROTATION_H_

// Pure host matcher and constant factor dequantizer (no TensorRT/CUDA
// dependency) for top-level Kronecker rotation chains:
//   1-stage (3 ops): RESHAPE -> FC(Rd) -> RESHAPE
//   2-stage (6 ops): RESHAPE -> FC(Rd) -> TRANSPOSE -> FC(Rm) -> TRANSPOSE ->
//                    RESHAPE
// where each FC applies a square factor matrix without bias, fused activation,
// or asymmetric input quantization on a split last dimension D = m * d.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <unordered_set>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_tfl_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/vendors/nvidia/compiler/moe_ext_encoding.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue_limits.h"

namespace litert::nvidia {

struct KroneckerRotationChain {
  // Operators of the chain in execution order (3 for 1-stage, 6 for 2-stage).
  std::vector<LiteRtOp> ops;
  LiteRtTensor input = nullptr;
  LiteRtTensor output = nullptr;
  // Square factor weight [d, d] of the first FULLY_CONNECTED (stage 1 = q2).
  LiteRtTensor q2 = nullptr;
  // Square factor weight [m, m] of the second FULLY_CONNECTED (stage 2 = q1),
  // or nullptr for a 1-stage chain.
  LiteRtTensor q1 = nullptr;
  int32_t rows = 0;
  int32_t dim = 0;
  int32_t d = 0;
  int32_t m = 0;
  bool two_stage = false;
};

namespace moe_input_rotation_internal {

inline bool IsFloatLike(litert::ElementType type) {
  return type == litert::ElementType::Float32 ||
         type == litert::ElementType::Float16;
}

inline std::optional<std::vector<int32_t>> PositiveStaticDims(
    const litert::compiler::Tensor& tensor) {
  const auto type = tensor.RankedTensorType();
  if (!type) return std::nullopt;
  const auto dims = type->Layout().Dimensions();
  if (dims.empty()) return std::nullopt;
  std::vector<int32_t> out;
  out.reserve(dims.size());
  for (int32_t d : dims) {
    if (d <= 0) return std::nullopt;
    out.push_back(d);
  }
  return out;
}

inline bool CheckedProduct(const std::vector<int32_t>& dims, size_t begin,
                           size_t end, int64_t* out) {
  int64_t prod = 1;
  for (size_t i = begin; i < end; ++i) {
    if (dims[i] <= 0 || prod > std::numeric_limits<int64_t>::max() / dims[i]) {
      return false;
    }
    prod *= dims[i];
  }
  *out = prod;
  return true;
}

inline bool SingleUseAsInput0(
    const litert::compiler::Tensor& tensor,
    const std::unordered_set<LiteRtTensor>* graph_outputs,
    litert::compiler::Op* user_out) {
  if (graph_outputs != nullptr && graph_outputs->count(tensor.Get()) != 0) {
    return false;
  }
  const auto uses = tensor.Uses();
  if (uses.size() != 1 || uses[0].user_arg_ind != 0) {
    return false;
  }
  *user_out = uses[0].user;
  return true;
}

inline std::optional<std::vector<int32_t>> ReadIntPerm(
    const litert::compiler::Tensor& tensor) {
  if (!tensor.HasWeights() || tensor.DefiningOp().has_value()) {
    return std::nullopt;
  }
  const auto dims = PositiveStaticDims(tensor);
  if (!dims || dims->size() != 1) return std::nullopt;
  const size_t n = static_cast<size_t>((*dims)[0]);
  const auto bytes = tensor.Weights().Bytes();
  std::vector<int32_t> perm(n);
  if (tensor.ElementType() == litert::ElementType::Int32) {
    if (bytes.size() != n * sizeof(int32_t)) return std::nullopt;
    std::memcpy(perm.data(), bytes.data(), bytes.size());
    return perm;
  }
  if (tensor.ElementType() == litert::ElementType::Int64) {
    if (bytes.size() != n * sizeof(int64_t)) return std::nullopt;
    for (size_t i = 0; i < n; ++i) {
      int64_t v = 0;
      std::memcpy(&v, bytes.data() + i * sizeof(int64_t), sizeof(v));
      if (v < std::numeric_limits<int32_t>::min() ||
          v > std::numeric_limits<int32_t>::max()) {
        return std::nullopt;
      }
      perm[i] = static_cast<int32_t>(v);
    }
    return perm;
  }
  return std::nullopt;
}

inline bool IsSwapLastTwoTranspose(const litert::compiler::Op& op,
                                   const std::vector<int32_t>& in_dims,
                                   std::vector<int32_t>* out_dims_out) {
  if (op.Code() != kLiteRtOpCodeTflTranspose || op.Inputs().size() != 2 ||
      op.Outputs().size() != 1 || in_dims.size() < 2) {
    return false;
  }
  const auto perm = ReadIntPerm(op.Inputs()[1]);
  if (!perm || perm->size() != in_dims.size()) return false;
  const size_t rank = in_dims.size();
  for (size_t i = 0; i < rank; ++i) {
    const size_t expected =
        i + 2 == rank ? rank - 1 : (i + 1 == rank ? rank - 2 : i);
    if ((*perm)[i] != static_cast<int32_t>(expected)) return false;
  }
  const litert::compiler::Tensor out = op.Outputs()[0];
  if (!IsFloatLike(out.ElementType())) return false;
  const auto out_dims = PositiveStaticDims(out);
  if (!out_dims || out_dims->size() != rank) return false;
  for (size_t i = 0; i < rank; ++i) {
    const size_t src =
        i + 2 == rank ? rank - 1 : (i + 1 == rank ? rank - 2 : i);
    if ((*out_dims)[i] != in_dims[src]) return false;
  }
  *out_dims_out = *out_dims;
  return true;
}

inline bool IsValidReshape(const litert::compiler::Op& op) {
  if (op.Code() != kLiteRtOpCodeTflReshape || op.Inputs().empty() ||
      op.Inputs().size() > 2 || op.Outputs().size() != 1) {
    return false;
  }
  if (op.Inputs().size() == 2 && (!op.Inputs()[1].HasWeights() ||
                                  op.Inputs()[1].DefiningOp().has_value())) {
    return false;
  }
  return true;
}

struct KroneckerFactorReader {
  int32_t n = 0;
  litert::ElementType elem = litert::ElementType::None;
  const uint8_t* data = nullptr;
  size_t byte_size = 0;
  bool per_tensor = false;
  float tensor_scale = 0.0f;
  int64_t tensor_zp = 0;
  LiteRtQuantizationPerChannel pc{};

  bool Init(const litert::compiler::Tensor& weight) {
    if (!weight.HasWeights() || weight.DefiningOp().has_value()) {
      return false;
    }
    const auto dims = PositiveStaticDims(weight);
    if (!dims || dims->size() != 2 || (*dims)[0] != (*dims)[1] ||
        (*dims)[0] < 1 || (*dims)[0] > kMoeHiddenRotationMaxDim) {
      return false;
    }
    n = (*dims)[0];
    const size_t count = static_cast<size_t>(n) * static_cast<size_t>(n);
    const auto bytes = weight.Weights().Bytes();
    data = bytes.data();
    byte_size = bytes.size();
    elem = weight.ElementType();

    if (elem == litert::ElementType::Float32) {
      return weight.QTypeId() == kLiteRtQuantizationNone &&
             byte_size == count * sizeof(float);
    }
    if (elem == litert::ElementType::Float16) {
      return weight.QTypeId() == kLiteRtQuantizationNone &&
             byte_size == count * sizeof(uint16_t);
    }
    if (elem != litert::ElementType::Int8 &&
        elem != litert::ElementType::Int4) {
      return false;
    }
    const size_t expected_bytes =
        elem == litert::ElementType::Int8 ? count : (count + 1) / 2;
    if (byte_size != expected_bytes) {
      return false;
    }

    const LiteRtQuantizationTypeId qtype = weight.QTypeId();
    if (qtype == kLiteRtQuantizationPerTensor) {
      const LiteRtQuantizationPerTensor pt = weight.PerTensorQuantization();
      if (!std::isfinite(pt.scale) || pt.scale <= 0.0f) return false;
      per_tensor = true;
      tensor_scale = pt.scale;
      tensor_zp = pt.zero_point;
      return true;
    }
    if (qtype == kLiteRtQuantizationPerChannel) {
      pc = weight.PerChannelQuantization();
      if (pc.scales == nullptr || pc.zero_points == nullptr ||
          pc.num_channels != static_cast<size_t>(n) ||
          (pc.quantized_dimension != 0 && pc.quantized_dimension != 1)) {
        return false;
      }
      for (size_t ch = 0; ch < pc.num_channels; ++ch) {
        if (!std::isfinite(pc.scales[ch]) || pc.scales[ch] <= 0.0f) {
          return false;
        }
      }
      return true;
    }
    return false;
  }

  bool ReadRow(size_t r, float* row_out) const {
    const size_t sn = static_cast<size_t>(n);
    const size_t row_base = r * sn;
    if (elem == litert::ElementType::Float32) {
      std::memcpy(row_out, data + row_base * sizeof(float), sn * sizeof(float));
      for (size_t c = 0; c < sn; ++c) {
        if (!std::isfinite(row_out[c])) return false;
      }
      return true;
    }
    if (elem == litert::ElementType::Float16) {
      for (size_t c = 0; c < sn; ++c) {
        uint16_t bits = 0;
        std::memcpy(&bits, data + (row_base + c) * sizeof(uint16_t),
                    sizeof(bits));
        const float v = MoeHalfBitsToFloat(bits);
        if (!std::isfinite(v)) return false;
        row_out[c] = v;
      }
      return true;
    }
    for (size_t c = 0; c < sn; ++c) {
      const size_t idx = row_base + c;
      int32_t q = 0;
      if (elem == litert::ElementType::Int8) {
        q = static_cast<int8_t>(data[idx]);
      } else {
        const uint8_t b = data[idx / 2];
        const int nib = (b >> ((idx & 1u) * 4u)) & 0xf;
        q = (nib & 0x8) ? (nib - 16) : nib;
      }
      double scale = 0.0;
      double zp = 0.0;
      if (per_tensor) {
        scale = static_cast<double>(tensor_scale);
        zp = static_cast<double>(tensor_zp);
      } else {
        const size_t ch = pc.quantized_dimension == 0 ? r : c;
        scale = static_cast<double>(pc.scales[ch]);
        zp = static_cast<double>(pc.zero_points[ch]);
      }
      const float v =
          static_cast<float>((static_cast<double>(q) - zp) * scale);
      if (!std::isfinite(v)) return false;
      row_out[c] = v;
    }
    return true;
  }
};

inline double DotDouble(const float* a, const float* b, size_t n) {
  double acc = 0.0;
  for (size_t i = 0; i < n; ++i) {
    acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return acc;
}

// Checks whether a large square factor matrix (above the fused prologue's
// factor limit) is orthogonal: for 8 evenly spaced rows i,
// ||q_i|^2 - 1| <= 0.05 and |q_i . q_j| <= 0.05 for every other row j != i.
// Dequantizes row-by-row so non-orthogonal linear projections fail on row 0
// without allocating an n x n float buffer.
inline bool IsKroneckerFactorOrthogonal(const KroneckerFactorReader& reader) {
  constexpr int kSampleRows = 8;
  constexpr double kTolerance = 0.05;
  const int32_t n = reader.n;
  if (n < kSampleRows) return false;
  const size_t sn = static_cast<size_t>(n);

  std::array<size_t, kSampleRows> sample_idx{};
  for (int k = 0; k < kSampleRows; ++k) {
    sample_idx[k] =
        static_cast<size_t>((static_cast<int64_t>(k) * n) / kSampleRows);
  }

  std::vector<float> sample_rows(static_cast<size_t>(kSampleRows) * sn);
  for (int k = 0; k < kSampleRows; ++k) {
    float* row_k = sample_rows.data() + static_cast<size_t>(k) * sn;
    if (!reader.ReadRow(sample_idx[k], row_k)) return false;
    const double norm_sq = DotDouble(row_k, row_k, sn);
    if (!std::isfinite(norm_sq) || std::fabs(norm_sq - 1.0) > kTolerance) {
      return false;
    }
  }

  for (int a = 0; a < kSampleRows; ++a) {
    const float* row_a = sample_rows.data() + static_cast<size_t>(a) * sn;
    for (int b = a + 1; b < kSampleRows; ++b) {
      const float* row_b = sample_rows.data() + static_cast<size_t>(b) * sn;
      const double dot = DotDouble(row_a, row_b, sn);
      if (!std::isfinite(dot) || std::fabs(dot) > kTolerance) return false;
    }
  }

  std::vector<float> row_j(sn);
  int next_sample = 0;
  for (size_t j = 0; j < sn; ++j) {
    if (next_sample < kSampleRows && j == sample_idx[next_sample]) {
      ++next_sample;
      continue;
    }
    if (!reader.ReadRow(j, row_j.data())) return false;
    for (int k = 0; k < kSampleRows; ++k) {
      const float* row_k = sample_rows.data() + static_cast<size_t>(k) * sn;
      const double dot = DotDouble(row_k, row_j.data(), sn);
      if (!std::isfinite(dot) || std::fabs(dot) > kTolerance) return false;
    }
  }
  return true;
}

}  // namespace moe_input_rotation_internal

// Validates and dequantizes a constant 2D square rotation factor weight [n, n]
// (FLOAT32, FLOAT16, or per-axis/per-tensor INT8/INT4 with any zero point) into
// row-major FP32 values. If `values_out` is null, validates only.
inline bool ReadKroneckerFactorMatrix(const litert::compiler::Tensor& weight,
                                      int32_t* dim_out,
                                      std::vector<float>* values_out) {
  moe_input_rotation_internal::KroneckerFactorReader reader;
  if (!reader.Init(weight)) {
    return false;
  }
  const int32_t n = reader.n;
  const size_t sn = static_cast<size_t>(n);
  const size_t count = sn * sn;
  if (values_out != nullptr) {
    values_out->resize(count);
    for (size_t r = 0; r < sn; ++r) {
      if (!reader.ReadRow(r, values_out->data() + r * sn)) {
        return false;
      }
    }
  } else if (reader.elem == litert::ElementType::Float32) {
    for (size_t i = 0; i < count; ++i) {
      float v = 0.0f;
      std::memcpy(&v, reader.data + i * sizeof(float), sizeof(v));
      if (!std::isfinite(v)) return false;
    }
  } else if (reader.elem == litert::ElementType::Float16) {
    for (size_t i = 0; i < count; ++i) {
      uint16_t bits = 0;
      std::memcpy(&bits, reader.data + i * sizeof(uint16_t), sizeof(bits));
      if (!std::isfinite(MoeHalfBitsToFloat(bits))) return false;
    }
  }
  if (dim_out != nullptr) *dim_out = n;
  return true;
}

namespace moe_input_rotation_internal {

inline bool ValidateSquareFactorFc(const litert::compiler::Op& fc,
                                   const std::vector<int32_t>& in_dims,
                                   int32_t* factor_dim_out,
                                   LiteRtTensor* weight_out) {
  if (fc.Code() != kLiteRtOpCodeTflFullyConnected || fc.Inputs().size() != 2 ||
      fc.Outputs().size() != 1 || in_dims.size() < 2) {
    return false;
  }
  const LiteRtCompilerContext* ctx = fc.ctx();
  if (ctx == nullptr) return false;
  uint32_t activation = litert::kActivationFunctionTypeNone;
  if (!LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                          get_fully_connected_fused_activation_option) ||
      ctx->get_fully_connected_fused_activation_option(fc.Get(), &activation) !=
          kLiteRtStatusOk ||
      activation != litert::kActivationFunctionTypeNone) {
    return false;
  }
  uint32_t weights_format = litert::kFullyConnectedOptionsWeightsFormatDefault;
  if (!LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                          get_fully_connected_weights_format_option) ||
      ctx->get_fully_connected_weights_format_option(
          fc.Get(), &weights_format) != kLiteRtStatusOk ||
      weights_format != litert::kFullyConnectedOptionsWeightsFormatDefault) {
    return false;
  }
  bool asymmetric = true;
  if (!LITERT_ABI_HAS_API(
          ctx, /*req_major=*/1,
          get_fully_connected_asymmetric_quantize_input_option) ||
      ctx->get_fully_connected_asymmetric_quantize_input_option(
          fc.Get(), &asymmetric) != kLiteRtStatusOk ||
      asymmetric) {
    return false;
  }
  if (in_dims.size() > 2) {
    bool keep_num_dims = false;
    if (!LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                            get_fully_connected_keep_num_dims_option) ||
        ctx->get_fully_connected_keep_num_dims_option(
            fc.Get(), &keep_num_dims) != kLiteRtStatusOk ||
        !keep_num_dims) {
      return false;
    }
  }
  const litert::compiler::Tensor out = fc.Outputs()[0];
  if (!IsFloatLike(out.ElementType())) return false;
  const auto out_dims = PositiveStaticDims(out);
  if (!out_dims || *out_dims != in_dims) return false;

  int32_t n = 0;
  const litert::compiler::Tensor weight = fc.Inputs()[1];
  KroneckerFactorReader reader;
  if (!reader.Init(weight) || reader.n != in_dims.back()) {
    return false;
  }
  n = reader.n;
  if (n > kLiteRtNvidiaRotatedLinearPrologueMaxFactor) {
    if (!IsKroneckerFactorOrthogonal(reader)) {
      return false;
    }
  } else if (!ReadKroneckerFactorMatrix(weight, &n, /*values_out=*/nullptr)) {
    return false;
  }
  *factor_dim_out = n;
  *weight_out = weight.Get();
  return true;
}

}  // namespace moe_input_rotation_internal

// Matches a 1-stage (3-op) or 2-stage (6-op) top-level Kronecker rotation chain
// starting at `first_reshape`. Returns std::nullopt if any invariant fails.
inline std::optional<KroneckerRotationChain> MatchKroneckerRotationChain(
    const litert::compiler::Op& first_reshape,
    const std::unordered_set<LiteRtTensor>* graph_outputs = nullptr) {
  using namespace moe_input_rotation_internal;
  if (!IsValidReshape(first_reshape)) return std::nullopt;
  const litert::compiler::Tensor x = first_reshape.Inputs()[0];
  if (x.HasWeights() || !IsFloatLike(x.ElementType())) return std::nullopt;
  const auto x_dims = PositiveStaticDims(x);
  if (!x_dims || x_dims->empty()) return std::nullopt;
  const int32_t dim = x_dims->back();
  int64_t rows64 = 1;
  if (!CheckedProduct(*x_dims, 0, x_dims->size() - 1, &rows64) || rows64 < 1 ||
      rows64 > std::numeric_limits<int32_t>::max()) {
    return std::nullopt;
  }
  int64_t total_elems = 0;
  if (!CheckedProduct(*x_dims, 0, x_dims->size(), &total_elems)) {
    return std::nullopt;
  }

  const litert::compiler::Tensor r1_out = first_reshape.Outputs()[0];
  if (!IsFloatLike(r1_out.ElementType())) return std::nullopt;
  const auto r1_dims = PositiveStaticDims(r1_out);
  if (!r1_dims || r1_dims->size() < 2) return std::nullopt;
  int64_t r1_elems = 0;
  if (!CheckedProduct(*r1_dims, 0, r1_dims->size(), &r1_elems) ||
      r1_elems != total_elems) {
    return std::nullopt;
  }

  litert::compiler::Op fc1;
  if (!SingleUseAsInput0(r1_out, graph_outputs, &fc1)) return std::nullopt;
  int32_t d = 0;
  LiteRtTensor q2 = nullptr;
  if (!ValidateSquareFactorFc(fc1, *r1_dims, &d, &q2)) return std::nullopt;
  if (d < 1 || dim % d != 0) return std::nullopt;
  const int32_t m = dim / d;
  if (m < 1 || d > kMoeHiddenRotationMaxDim || m > kMoeHiddenRotationMaxDim) {
    return std::nullopt;
  }

  litert::compiler::Op after_fc1;
  if (!SingleUseAsInput0(fc1.Outputs()[0], graph_outputs, &after_fc1)) {
    return std::nullopt;
  }

  // 1-stage (3 ops): RESHAPE -> FC(Rd) -> RESHAPE.
  if (after_fc1.Code() == kLiteRtOpCodeTflReshape) {
    // Require the first reshape to actually split the last dimension (d < dim)
    // so a plain square projection wrapped in identity or batch-squeezing
    // reshapes never matches.
    if (*r1_dims == *x_dims || d >= dim || !IsValidReshape(after_fc1)) {
      return std::nullopt;
    }
    const litert::compiler::Tensor out = after_fc1.Outputs()[0];
    if (!IsFloatLike(out.ElementType())) return std::nullopt;
    const auto out_dims = PositiveStaticDims(out);
    if (!out_dims || *out_dims != *x_dims) return std::nullopt;

    KroneckerRotationChain chain;
    chain.ops = {first_reshape.Get(), fc1.Get(), after_fc1.Get()};
    chain.input = x.Get();
    chain.output = out.Get();
    chain.q2 = q2;
    chain.q1 = nullptr;
    chain.rows = static_cast<int32_t>(rows64);
    chain.dim = dim;
    chain.d = d;
    chain.m = m;
    chain.two_stage = false;
    return chain;
  }

  // 2-stage (6 ops): RESHAPE([.., m, d]) -> FC(Rd) -> TRANSPOSE -> FC(Rm) ->
  //                  TRANSPOSE -> RESHAPE(x_dims).
  if ((*r1_dims)[r1_dims->size() - 2] != m) return std::nullopt;
  int64_t r1_leading = 1;
  if (!CheckedProduct(*r1_dims, 0, r1_dims->size() - 2, &r1_leading) ||
      r1_leading != rows64) {
    return std::nullopt;
  }
  std::vector<int32_t> tr1_dims;
  if (!IsSwapLastTwoTranspose(after_fc1, *r1_dims, &tr1_dims)) {
    return std::nullopt;
  }

  litert::compiler::Op fc2;
  if (!SingleUseAsInput0(after_fc1.Outputs()[0], graph_outputs, &fc2)) {
    return std::nullopt;
  }
  int32_t q1_dim = 0;
  LiteRtTensor q1 = nullptr;
  if (!ValidateSquareFactorFc(fc2, tr1_dims, &q1_dim, &q1) || q1_dim != m) {
    return std::nullopt;
  }

  litert::compiler::Op tr2;
  if (!SingleUseAsInput0(fc2.Outputs()[0], graph_outputs, &tr2)) {
    return std::nullopt;
  }
  std::vector<int32_t> tr2_dims;
  if (!IsSwapLastTwoTranspose(tr2, tr1_dims, &tr2_dims) ||
      tr2_dims != *r1_dims) {
    return std::nullopt;
  }

  litert::compiler::Op last_reshape;
  if (!SingleUseAsInput0(tr2.Outputs()[0], graph_outputs, &last_reshape) ||
      !IsValidReshape(last_reshape)) {
    return std::nullopt;
  }
  const litert::compiler::Tensor out = last_reshape.Outputs()[0];
  if (!IsFloatLike(out.ElementType())) return std::nullopt;
  const auto out_dims = PositiveStaticDims(out);
  if (!out_dims || *out_dims != *x_dims) return std::nullopt;

  KroneckerRotationChain chain;
  chain.ops = {first_reshape.Get(), fc1.Get(), after_fc1.Get(),
               fc2.Get(),           tr2.Get(), last_reshape.Get()};
  chain.input = x.Get();
  chain.output = out.Get();
  chain.q2 = q2;
  chain.q1 = q1;
  chain.rows = static_cast<int32_t>(rows64);
  chain.dim = dim;
  chain.d = d;
  chain.m = m;
  chain.two_stage = true;
  return chain;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_INPUT_ROTATION_H_
