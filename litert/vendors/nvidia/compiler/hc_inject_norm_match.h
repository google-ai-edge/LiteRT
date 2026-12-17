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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_HC_INJECT_NORM_MATCH_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_HC_INJECT_NORM_MATCH_H_

// Pure host matcher (no TensorRT/CUDA dependency) for multi-stream residual
// injection and grouped RMS norm subgraphs lowered to LiteRtNvidiaHcInjectNorm
// (trtllm/hc_inject_norm.h):
//   - Optional gated shared-expert combine (kMoe):
//       S = ADD(experts, MUL(LOGISTIC(CAST?(gate_logit)), shared))
//   - Optional residual stream injection (kSub / kMoe):
//       H' = ADD(H, MUL(S, MUL(2.0, LOGISTIC(SLICE?(inject_logits)))))
//   - Optional grouped RMS norm (has_norm):
//       Z  = MUL?(odml.rms_norm(H' as [.., streams, width], ones, eps), scale)
// with single-use (and, between H' and odml.rms_norm, shared) RESHAPEs.
//
// Exactness guard: odml.rms_norm's internal FP32 weight must be absent or all
// 1.0f because the fused kernel applies the outer per-stream scale in BF16
// after narrowing, whereas LowerCompositeRmsNorm applies odml.rms_norm's
// internal weight in FP32 before narrowing.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_tfl_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/compiler/cc/litert_op_options.h"

namespace litert::nvidia {

// Matches LiteRtNvidiaHcInject in trtllm/hc_inject_norm.h.
enum class HcInjectNormKind : int32_t {
  kNone = 0,
  kSub = 1,
  kMoe = 2,
};

struct HcInjectNormMatch {
  HcInjectNormKind kind = HcInjectNormKind::kNone;
  bool has_norm = false;
  int32_t rows = 0;
  int32_t streams = 0;
  int32_t width = 0;
  int32_t logits_stride = 0;
  int32_t logits_offset = 0;
  float eps = 1e-6f;

  // Dynamic input tensors (float-like, non-constant).
  LiteRtTensor streams_in = nullptr;
  LiteRtTensor sub = nullptr;
  LiteRtTensor shared = nullptr;
  LiteRtTensor gate_logit = nullptr;
  LiteRtTensor inject_logits = nullptr;

  // Constant post-norm per-stream scale (nullptr means all ones).
  LiteRtTensor scale = nullptr;

  // External output views to publish: `streams_out_views` holds H' (and any
  // absorbed reshapes between ADD and odml.rms_norm) that have consumers
  // outside `members` or are graph outputs; `normed_out` is the norm/scale
  // output when `has_norm` is true.
  std::vector<LiteRtTensor> streams_out_views;
  LiteRtTensor normed_out = nullptr;

  // All ops absorbed into this fused plugin and its anchor (latest in
  // topological order).
  std::vector<LiteRtOp> members;
  LiteRtOp anchor = nullptr;
};

namespace hc_inject_norm_match_internal {

constexpr int32_t kMaxStreams = 8;
constexpr int32_t kMaxWidth = 8192;

inline bool IsFloatLike(litert::ElementType type) {
  return type == litert::ElementType::Float32 ||
         type == litert::ElementType::Float16;
}

inline bool IsUnquantizedFloat(const litert::compiler::Tensor& t) {
  return IsFloatLike(t.ElementType()) && t.QTypeId() == kLiteRtQuantizationNone;
}

inline std::optional<std::vector<int32_t>> PositiveStaticDims(
    const litert::compiler::Tensor& t) {
  const auto type = t.RankedTensorType();
  if (!type) return std::nullopt;
  const auto dims = type->Layout().Dimensions();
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

inline std::optional<int64_t> TotalElements(const litert::compiler::Tensor& t) {
  const auto dims = PositiveStaticDims(t);
  if (!dims) return std::nullopt;
  int64_t prod = 1;
  if (!CheckedProduct(*dims, 0, dims->size(), &prod)) return std::nullopt;
  return prod;
}

inline bool HasNoFusedActivation(const litert::compiler::Op& op) {
  const LiteRtCompilerContext* ctx = op.ctx();
  if (ctx == nullptr) return false;
  uint32_t act = litert::kActivationFunctionTypeNone;
  if (op.Code() == kLiteRtOpCodeTflAdd) {
    return LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                              get_add_fused_activation_option) &&
           ctx->get_add_fused_activation_option(op.Get(), &act) ==
               kLiteRtStatusOk &&
           act == litert::kActivationFunctionTypeNone;
  }
  if (op.Code() == kLiteRtOpCodeTflMul) {
    return LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                              get_mul_fused_activation_option) &&
           ctx->get_mul_fused_activation_option(op.Get(), &act) ==
               kLiteRtStatusOk &&
           act == litert::kActivationFunctionTypeNone;
  }
  return false;
}

inline std::optional<const char*> CompositeName(
    const litert::compiler::Op& op) {
  if (op.Code() != kLiteRtOpCodeShloComposite) return std::nullopt;
  const LiteRtCompilerContext* ctx = op.ctx();
  if (ctx == nullptr ||
      !LITERT_ABI_HAS_API(ctx, /*req_major=*/1, get_shlo_composite_op_name)) {
    return std::nullopt;
  }
  const char* name = nullptr;
  if (ctx->get_shlo_composite_op_name(op.Get(), &name) != kLiteRtStatusOk ||
      name == nullptr) {
    return std::nullopt;
  }
  return name;
}

inline float HalfBitsToFloat(uint16_t half) {
  const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
  const uint32_t exponent = (half >> 10) & 0x1Fu;
  const uint32_t mantissa = half & 0x3FFu;
  if (exponent == 0) {
    const float mag = std::ldexp(static_cast<float>(mantissa), -24);
    return (half & 0x8000u) ? -mag : mag;
  }
  uint32_t bits = 0;
  if (exponent == 31) {
    bits = sign | 0x7F800000u | (mantissa << 13);
  } else {
    bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
  }
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

inline std::optional<float> ReadFloatScalar(const litert::compiler::Tensor& t) {
  if (!t.HasWeights() || t.GetDefiningOp().HasValue() ||
      !IsUnquantizedFloat(t)) {
    return std::nullopt;
  }
  const auto total = TotalElements(t);
  if (!total || *total != 1) return std::nullopt;
  const auto bytes = t.Weights().Bytes();
  if (t.ElementType() == litert::ElementType::Float32) {
    if (bytes.size() != sizeof(float)) return std::nullopt;
    float v = 0.0f;
    std::memcpy(&v, bytes.data(), sizeof(v));
    return v;
  }
  if (bytes.size() != sizeof(uint16_t)) return std::nullopt;
  uint16_t h = 0;
  std::memcpy(&h, bytes.data(), sizeof(h));
  return HalfBitsToFloat(h);
}

inline std::optional<std::vector<int32_t>> ReadIntVector(
    const litert::compiler::Tensor& t) {
  if (!t.HasWeights() || t.GetDefiningOp().HasValue()) return std::nullopt;
  const auto dims = PositiveStaticDims(t);
  if (!dims || dims->size() != 1) return std::nullopt;
  const size_t n = static_cast<size_t>((*dims)[0]);
  const auto bytes = t.Weights().Bytes();
  std::vector<int32_t> out(n);
  if (t.ElementType() == litert::ElementType::Int32) {
    if (bytes.size() != n * sizeof(int32_t)) return std::nullopt;
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
  }
  if (t.ElementType() == litert::ElementType::Int64) {
    if (bytes.size() != n * sizeof(int64_t)) return std::nullopt;
    for (size_t i = 0; i < n; ++i) {
      int64_t v = 0;
      std::memcpy(&v, bytes.data() + i * sizeof(int64_t), sizeof(v));
      if (v < std::numeric_limits<int32_t>::min() ||
          v > std::numeric_limits<int32_t>::max()) {
        return std::nullopt;
      }
      out[i] = static_cast<int32_t>(v);
    }
    return out;
  }
  return std::nullopt;
}

inline bool IsAvailableOp(LiteRtOp op,
                          const std::unordered_map<LiteRtOp, size_t>& op_order,
                          const std::unordered_set<LiteRtOp>& excluded,
                          const std::unordered_set<LiteRtOp>& claimed) {
  return op != nullptr && op_order.count(op) != 0 && excluded.count(op) == 0 &&
         claimed.count(op) == 0;
}

inline bool IsSingleInternalUse(
    const litert::compiler::Tensor& t,
    const std::unordered_set<LiteRtTensor>& graph_outputs) {
  return graph_outputs.count(t.Get()) == 0 && t.Uses().size() == 1;
}

// Walks backward through single-use float RESHAPEs (preserving element count).
inline litert::compiler::Tensor WalkBackSingleUseReshapes(
    litert::compiler::Tensor t,
    const std::unordered_map<LiteRtOp, size_t>& op_order,
    const std::unordered_set<LiteRtOp>& excluded,
    const std::unordered_set<LiteRtOp>& claimed,
    const std::unordered_set<LiteRtTensor>& graph_outputs,
    std::vector<LiteRtOp>& members) {
  while (IsSingleInternalUse(t, graph_outputs)) {
    const auto def = t.GetDefiningOp();
    if (!def || def->Code() != kLiteRtOpCodeTflReshape ||
        def->Inputs().empty() || def->Outputs().size() != 1 ||
        !IsAvailableOp(def->Get(), op_order, excluded, claimed)) {
      break;
    }
    const litert::compiler::Tensor src = def->Inputs()[0];
    if (src.HasWeights() || !IsUnquantizedFloat(src)) break;
    const auto t_el = TotalElements(t);
    const auto s_el = TotalElements(src);
    if (!t_el || !s_el || *t_el != *s_el) break;
    members.push_back(def->Get());
    t = src;
  }
  return t;
}

// Checks whether a tensor with dims `src` broadcasts right-aligned to `out`
// with exact dim match on every axis where `src` is not 1, and checks that
// `a` and `b` together broadcast to `out`.
inline bool CheckBroadcast(const std::vector<int32_t>& a,
                           const std::vector<int32_t>& b,
                           const std::vector<int32_t>& out) {
  const size_t rank = std::max(a.size(), b.size());
  if (out.size() != rank) return false;
  for (size_t i = 0; i < rank; ++i) {
    const int32_t da = i < a.size() ? a[a.size() - 1 - i] : 1;
    const int32_t db = i < b.size() ? b[b.size() - 1 - i] : 1;
    const int32_t dout = out[rank - 1 - i];
    if ((da != dout && da != 1) || (db != dout && db != 1) ||
        std::max(da, db) != dout) {
      return false;
    }
  }
  return true;
}

inline int32_t DimFromRight(const std::vector<int32_t>& dims, size_t ridx) {
  return ridx < dims.size() ? dims[dims.size() - 1 - ridx] : 1;
}

// Validates that `dims` has leading dims (all axes before the last `tail`
// axes) matching `ref_dims`'s leading dims (before its last `ref_tail` axes)
// up to leading size-1 axes, with identical product `rows`.
inline bool SameLeadingRows(const std::vector<int32_t>& dims, size_t tail,
                            const std::vector<int32_t>& ref_dims,
                            size_t ref_tail, int64_t expected_rows) {
  const size_t lead = dims.size() > tail ? dims.size() - tail : 0;
  const size_t ref_lead =
      ref_dims.size() > ref_tail ? ref_dims.size() - ref_tail : 0;
  int64_t prod = 1;
  if (!CheckedProduct(dims, 0, lead, &prod) || prod != expected_rows) {
    return false;
  }
  const size_t max_lead = std::max(lead, ref_lead);
  for (size_t i = 0; i < max_lead; ++i) {
    const int32_t d = i < lead ? dims[lead - 1 - i] : 1;
    const int32_t r = i < ref_lead ? ref_dims[ref_lead - 1 - i] : 1;
    if (d != r) return false;
  }
  return true;
}

// Validates whether `scale_const` is a constant float tensor whose shape
// broadcasts to `norm_operand` (which holds `rows * streams * width` values)
// with one value per (stream, channel), per channel, or scalar, never varying
// across rows.
inline bool IsValidPostNormScale(const litert::compiler::Tensor& scale_const,
                                 const litert::compiler::Tensor& norm_operand,
                                 int32_t streams, int32_t width) {
  if (!scale_const.HasWeights() || scale_const.GetDefiningOp().HasValue() ||
      !IsUnquantizedFloat(scale_const)) {
    return false;
  }
  const auto sdims = PositiveStaticDims(scale_const);
  const auto ndims = PositiveStaticDims(norm_operand);
  if (!sdims || !ndims || ndims->empty()) return false;
  const auto count = TotalElements(scale_const);
  if (!count) return false;
  const size_t elem_bytes =
      scale_const.ElementType() == litert::ElementType::Float32
          ? sizeof(float)
          : sizeof(uint16_t);
  if (scale_const.Weights().Bytes().size() !=
      static_cast<size_t>(*count) * elem_bytes) {
    return false;
  }
  const int64_t sw = static_cast<int64_t>(streams) * width;
  if (*count == 1) return true;
  if (sdims->empty()) return false;
  // Flat [.., streams * width] layout.
  if (ndims->back() == sw) {
    if (*count != sw || sdims->back() != sw) return false;
    for (size_t i = 0; i + 1 < sdims->size(); ++i) {
      if ((*sdims)[i] != 1) return false;
    }
    return true;
  }
  // Grouped [.., streams, width] layout.
  if (ndims->size() >= 2 && (*ndims)[ndims->size() - 2] == streams &&
      ndims->back() == width) {
    if (*count == width) {
      if (sdims->back() != width) return false;
      for (size_t i = 0; i + 1 < sdims->size(); ++i) {
        if ((*sdims)[i] != 1) return false;
      }
      return true;
    }
    if (*count == sw) {
      if (sdims->size() < 2 || (*sdims)[sdims->size() - 2] != streams ||
          sdims->back() != width) {
        return false;
      }
      for (size_t i = 0; i + 2 < sdims->size(); ++i) {
        if ((*sdims)[i] != 1) return false;
      }
      return true;
    }
  }
  return false;
}

// Checks that an odml.rms_norm composite has weight absent or FP32 all-1.0f
// (so the fused kernel's post-narrow BF16 scale matches exact rounding), and
// returns its epsilon.
inline std::optional<float> CheckOnesRmsNorm(const litert::compiler::Op& op,
                                             int32_t width) {
  const auto name = CompositeName(op);
  if (!name || std::strcmp(*name, "odml.rms_norm") != 0 ||
      op.Outputs().size() != 1 ||
      (op.Inputs().size() != 1 && op.Inputs().size() != 2)) {
    return std::nullopt;
  }
  if (op.Inputs().size() == 2) {
    const litert::compiler::Tensor w = op.Inputs()[1];
    if (!w.HasWeights() || w.GetDefiningOp().HasValue() ||
        w.ElementType() != litert::ElementType::Float32 ||
        w.QTypeId() != kLiteRtQuantizationNone) {
      return std::nullopt;
    }
    const auto bytes = w.Weights().Bytes();
    if (bytes.size() != static_cast<size_t>(width) * sizeof(float)) {
      return std::nullopt;
    }
    for (int32_t i = 0; i < width; ++i) {
      float v = 0.0f;
      std::memcpy(&v, bytes.data() + static_cast<size_t>(i) * sizeof(float),
                  sizeof(float));
      if (v != 1.0f) return std::nullopt;
    }
  }
  float eps = 1e-6f;
  litert::compiler::CompositeOptions options;
  if (options.InitFromOp(op.ctx(), op.Get()) == kLiteRtStatusOk &&
      options.attributes_map.has_value() &&
      !options.attributes_map.value()["epsilon"].IsNull()) {
    eps = options.attributes_map.value()["epsilon"].AsFloat();
  }
  if (!std::isfinite(eps) || eps < 0.0f) return std::nullopt;
  return eps;
}

// Optionally absorbs a single-use last-axis TFL_SLICE or TFL_STRIDED_SLICE
// producing `logits` [.., streams] from a wider tensor [.., stride].
inline void TryAbsorbLastAxisSlice(
    litert::compiler::Tensor& logits, int32_t rows, int32_t streams,
    int32_t& logits_stride, int32_t& logits_offset,
    const std::unordered_map<LiteRtOp, size_t>& op_order,
    const std::unordered_set<LiteRtOp>& excluded,
    const std::unordered_set<LiteRtOp>& claimed,
    const std::unordered_set<LiteRtTensor>& graph_outputs,
    std::vector<LiteRtOp>& members) {
  logits_stride = streams;
  logits_offset = 0;
  if (!IsSingleInternalUse(logits, graph_outputs)) return;
  const auto def = logits.GetDefiningOp();
  if (!def || !IsAvailableOp(def->Get(), op_order, excluded, claimed) ||
      def->Inputs().empty() || def->Outputs().size() != 1) {
    return;
  }
  const litert::compiler::Tensor src = def->Inputs()[0];
  if (src.HasWeights() || !IsUnquantizedFloat(src)) return;
  const auto src_dims = PositiveStaticDims(src);
  if (!src_dims || src_dims->empty() || src_dims->size() > 8) return;
  const size_t rank = src_dims->size();
  int64_t src_rows = 1;
  if (!CheckedProduct(*src_dims, 0, rank - 1, &src_rows) || src_rows != rows) {
    return;
  }
  const int32_t stride = src_dims->back();
  if (stride < streams) return;

  if (def->Code() == kLiteRtOpCodeTflSlice && def->Inputs().size() == 3) {
    const auto begin = ReadIntVector(def->Inputs()[1]);
    const auto size = ReadIntVector(def->Inputs()[2]);
    if (!begin || !size || begin->size() != rank || size->size() != rank) {
      return;
    }
    for (size_t a = 0; a + 1 < rank; ++a) {
      if ((*begin)[a] != 0 ||
          ((*size)[a] != -1 && (*size)[a] != (*src_dims)[a])) {
        return;
      }
    }
    const int32_t off = begin->back();
    const int32_t len = size->back() == -1 ? stride - off : size->back();
    if (off < 0 || len != streams ||
        static_cast<int64_t>(off) + streams > stride) {
      return;
    }
    members.push_back(def->Get());
    logits = src;
    logits_stride = stride;
    logits_offset = off;
    return;
  }

  if (def->Code() == kLiteRtOpCodeTflStridedSlice &&
      def->Inputs().size() == 4) {
    const LiteRtCompilerContext* ctx = def->ctx();
    if (ctx == nullptr ||
        !LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                            get_strided_slice_begin_mask_option) ||
        !LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                            get_strided_slice_end_mask_option) ||
        !LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                            get_strided_slice_shrink_axis_mask_option) ||
        !LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                            get_strided_slice_ellipsis_mask_option) ||
        !LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                            get_strided_slice_new_axis_mask_option) ||
        !LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                            get_strided_slice_offset_option)) {
      return;
    }
    int32_t begin_mask = 0;
    int32_t end_mask = 0;
    int32_t shrink_mask = 0;
    int32_t ellipsis_mask = 0;
    int32_t new_axis_mask = 0;
    bool offset_flag = false;
    if (ctx->get_strided_slice_begin_mask_option(def->Get(), &begin_mask) !=
            kLiteRtStatusOk ||
        ctx->get_strided_slice_end_mask_option(def->Get(), &end_mask) !=
            kLiteRtStatusOk ||
        ctx->get_strided_slice_shrink_axis_mask_option(
            def->Get(), &shrink_mask) != kLiteRtStatusOk ||
        ctx->get_strided_slice_ellipsis_mask_option(
            def->Get(), &ellipsis_mask) != kLiteRtStatusOk ||
        ctx->get_strided_slice_new_axis_mask_option(
            def->Get(), &new_axis_mask) != kLiteRtStatusOk ||
        ctx->get_strided_slice_offset_option(def->Get(), &offset_flag) !=
            kLiteRtStatusOk) {
      return;
    }
    if (shrink_mask != 0 || ellipsis_mask != 0 || new_axis_mask != 0 ||
        offset_flag) {
      return;
    }
    const auto begin = ReadIntVector(def->Inputs()[1]);
    const auto end = ReadIntVector(def->Inputs()[2]);
    const auto strides = ReadIntVector(def->Inputs()[3]);
    if (!begin || !end || !strides || begin->size() != rank ||
        end->size() != rank || strides->size() != rank) {
      return;
    }
    for (size_t a = 0; a < rank; ++a) {
      if ((*strides)[a] != 1) return;
      const int32_t dim = (*src_dims)[a];
      int32_t b = 0;
      if ((begin_mask & (1 << a)) == 0) {
        b = (*begin)[a] < 0 ? (*begin)[a] + dim : (*begin)[a];
        b = std::max<int32_t>(0, std::min<int32_t>(b, dim));
      }
      int32_t e = dim;
      if ((end_mask & (1 << a)) == 0) {
        e = (*end)[a] < 0 ? (*end)[a] + dim : (*end)[a];
        e = std::max<int32_t>(0, std::min<int32_t>(e, dim));
      }
      if (a + 1 < rank) {
        if (b != 0 || e != dim) return;
      } else {
        if (b < 0 || e > dim || e - b != streams) return;
        members.push_back(def->Get());
        logits = src;
        logits_stride = stride;
        logits_offset = b;
      }
    }
  }
}

struct InjectParts {
  HcInjectNormKind kind = HcInjectNormKind::kSub;
  int32_t rows = 0;
  int32_t streams = 0;
  int32_t width = 0;
  int32_t logits_stride = 0;
  int32_t logits_offset = 0;
  LiteRtTensor streams_in = nullptr;
  LiteRtTensor sub = nullptr;
  LiteRtTensor shared = nullptr;
  LiteRtTensor gate_logit = nullptr;
  LiteRtTensor inject_logits = nullptr;
  std::vector<LiteRtOp> members;
};

// Optionally upgrades `sub` from plain kSub to kMoe when `sub` is
// ADD(experts, MUL(LOGISTIC(CAST?(gate_logit)), shared)).
inline void TryMatchMoeSharedGate(
    const litert::compiler::Tensor& sub_tensor, int32_t rows, int32_t width,
    const std::unordered_map<LiteRtOp, size_t>& op_order,
    const std::unordered_set<LiteRtOp>& excluded,
    const std::unordered_set<LiteRtOp>& claimed,
    const std::unordered_set<LiteRtTensor>& graph_outputs, InjectParts& out) {
  if (!IsSingleInternalUse(sub_tensor, graph_outputs)) return;
  const auto sub_add = sub_tensor.GetDefiningOp();
  if (!sub_add || sub_add->Code() != kLiteRtOpCodeTflAdd ||
      sub_add->Inputs().size() != 2 || sub_add->Outputs().size() != 1 ||
      !HasNoFusedActivation(*sub_add) ||
      !IsAvailableOp(sub_add->Get(), op_order, excluded, claimed)) {
    return;
  }
  const auto add_out_dims = PositiveStaticDims(sub_add->Outputs()[0]);
  if (!add_out_dims) return;
  const auto add_d0 = PositiveStaticDims(sub_add->Inputs()[0]);
  const auto add_d1 = PositiveStaticDims(sub_add->Inputs()[1]);
  if (!add_d0 || !add_d1 || !CheckBroadcast(*add_d0, *add_d1, *add_out_dims)) {
    return;
  }
  const int64_t expected_sub = static_cast<int64_t>(rows) * width;
  const auto e0 = TotalElements(sub_add->Inputs()[0]);
  const auto e1 = TotalElements(sub_add->Inputs()[1]);
  if (!e0 || !e1 || *e0 != expected_sub || *e1 != expected_sub) return;

  for (int m_side = 0; m_side < 2; ++m_side) {
    std::vector<LiteRtOp> local_members;
    local_members.push_back(sub_add->Get());
    const litert::compiler::Tensor gated_t =
        WalkBackSingleUseReshapes(sub_add->Inputs()[m_side], op_order, excluded,
                                  claimed, graph_outputs, local_members);
    if (!IsSingleInternalUse(gated_t, graph_outputs)) continue;
    const auto sh_mul = gated_t.GetDefiningOp();
    if (!sh_mul || sh_mul->Code() != kLiteRtOpCodeTflMul ||
        sh_mul->Inputs().size() != 2 || sh_mul->Outputs().size() != 1 ||
        !HasNoFusedActivation(*sh_mul) ||
        !IsAvailableOp(sh_mul->Get(), op_order, excluded, claimed)) {
      continue;
    }
    const auto mul_out_dims = PositiveStaticDims(sh_mul->Outputs()[0]);
    const auto mul_d0 = PositiveStaticDims(sh_mul->Inputs()[0]);
    const auto mul_d1 = PositiveStaticDims(sh_mul->Inputs()[1]);
    if (!mul_out_dims || mul_out_dims->empty() || !mul_d0 || !mul_d1 ||
        !CheckBroadcast(*mul_d0, *mul_d1, *mul_out_dims) ||
        mul_out_dims->back() != width) {
      continue;
    }
    local_members.push_back(sh_mul->Get());

    for (int s_side = 0; s_side < 2; ++s_side) {
      const auto& gate_dims = s_side == 0 ? *mul_d0 : *mul_d1;
      const auto& sh_dims = s_side == 0 ? *mul_d1 : *mul_d0;
      if (DimFromRight(gate_dims, 0) != 1 ||
          !SameLeadingRows(gate_dims, 1, *mul_out_dims, 1, rows)) {
        continue;
      }
      const auto sh_el = TotalElements(sh_mul->Inputs()[1 - s_side]);
      if (!sh_el || *sh_el != expected_sub || sh_dims.empty() ||
          sh_dims.back() != width) {
        continue;
      }
      std::vector<LiteRtOp> gate_members = local_members;
      const litert::compiler::Tensor sig_t = WalkBackSingleUseReshapes(
          sh_mul->Inputs()[s_side], op_order, excluded, claimed, graph_outputs,
          gate_members);
      if (!IsSingleInternalUse(sig_t, graph_outputs)) continue;
      const auto sh_sig = sig_t.GetDefiningOp();
      if (!sh_sig || sh_sig->Code() != kLiteRtOpCodeTflLogistic ||
          sh_sig->Inputs().size() != 1 || sh_sig->Outputs().size() != 1 ||
          !IsAvailableOp(sh_sig->Get(), op_order, excluded, claimed)) {
        continue;
      }
      gate_members.push_back(sh_sig->Get());
      litert::compiler::Tensor gate_in =
          WalkBackSingleUseReshapes(sh_sig->Inputs()[0], op_order, excluded,
                                    claimed, graph_outputs, gate_members);
      // Optional single-use float->float CAST right before the gate sigmoid.
      if (IsSingleInternalUse(gate_in, graph_outputs)) {
        const auto cast_op = gate_in.GetDefiningOp();
        if (cast_op && cast_op->Code() == kLiteRtOpCodeTflCast &&
            cast_op->Inputs().size() == 1 && cast_op->Outputs().size() == 1 &&
            IsAvailableOp(cast_op->Get(), op_order, excluded, claimed) &&
            !cast_op->Inputs()[0].HasWeights() &&
            IsUnquantizedFloat(cast_op->Inputs()[0])) {
          gate_members.push_back(cast_op->Get());
          gate_in = WalkBackSingleUseReshapes(cast_op->Inputs()[0], op_order,
                                              excluded, claimed, graph_outputs,
                                              gate_members);
        }
      }
      const auto gate_el = TotalElements(gate_in);
      if (gate_in.HasWeights() || !IsUnquantizedFloat(gate_in) || !gate_el ||
          *gate_el != rows) {
        continue;
      }
      const litert::compiler::Tensor shared_in = WalkBackSingleUseReshapes(
          sh_mul->Inputs()[1 - s_side], op_order, excluded, claimed,
          graph_outputs, gate_members);
      const litert::compiler::Tensor experts_in = WalkBackSingleUseReshapes(
          sub_add->Inputs()[1 - m_side], op_order, excluded, claimed,
          graph_outputs, gate_members);
      if (shared_in.HasWeights() || !IsUnquantizedFloat(shared_in) ||
          experts_in.HasWeights() || !IsUnquantizedFloat(experts_in)) {
        continue;
      }
      out.kind = HcInjectNormKind::kMoe;
      out.sub = experts_in.Get();
      out.shared = shared_in.Get();
      out.gate_logit = gate_in.Get();
      out.members.insert(out.members.end(), gate_members.begin(),
                         gate_members.end());
      return;
    }
  }
}

// Matches H' = ADD(H, MUL(sub, MUL(2.0, LOGISTIC(SLICE?(inject_logits)))))
// anchored at `add_op`. If `expected_streams > 0`, requires matching
// `(expected_rows, expected_streams, expected_width)`; otherwise infers them.
inline std::optional<InjectParts> MatchInjectAtAdd(
    const litert::compiler::Op& add_op, int32_t expected_rows,
    int32_t expected_streams, int32_t expected_width,
    const std::unordered_map<LiteRtOp, size_t>& op_order,
    const std::unordered_set<LiteRtOp>& excluded,
    const std::unordered_set<LiteRtOp>& claimed,
    const std::unordered_set<LiteRtTensor>& graph_outputs) {
  if (add_op.Code() != kLiteRtOpCodeTflAdd || add_op.Inputs().size() != 2 ||
      add_op.Outputs().size() != 1 || !HasNoFusedActivation(add_op) ||
      !IsAvailableOp(add_op.Get(), op_order, excluded, claimed)) {
    return std::nullopt;
  }
  const litert::compiler::Tensor h_out = add_op.Outputs()[0];
  if (!IsUnquantizedFloat(h_out)) return std::nullopt;
  const auto add_out_dims = PositiveStaticDims(h_out);
  const auto add_d0 = PositiveStaticDims(add_op.Inputs()[0]);
  const auto add_d1 = PositiveStaticDims(add_op.Inputs()[1]);
  if (!add_out_dims || !add_d0 || !add_d1 ||
      !CheckBroadcast(*add_d0, *add_d1, *add_out_dims)) {
    return std::nullopt;
  }
  const auto add_total = TotalElements(h_out);
  const auto t0 = TotalElements(add_op.Inputs()[0]);
  const auto t1 = TotalElements(add_op.Inputs()[1]);
  if (!add_total || !t0 || !t1 || *t0 != *add_total || *t1 != *add_total) {
    return std::nullopt;
  }

  for (int side = 0; side < 2; ++side) {
    std::vector<LiteRtOp> members;
    members.push_back(add_op.Get());
    const litert::compiler::Tensor inj_t =
        WalkBackSingleUseReshapes(add_op.Inputs()[side], op_order, excluded,
                                  claimed, graph_outputs, members);
    if (!IsSingleInternalUse(inj_t, graph_outputs)) continue;
    const auto inj_mul = inj_t.GetDefiningOp();
    if (!inj_mul || inj_mul->Code() != kLiteRtOpCodeTflMul ||
        inj_mul->Inputs().size() != 2 || inj_mul->Outputs().size() != 1 ||
        !HasNoFusedActivation(*inj_mul) ||
        !IsAvailableOp(inj_mul->Get(), op_order, excluded, claimed)) {
      continue;
    }
    const auto mul_out_dims = PositiveStaticDims(inj_mul->Outputs()[0]);
    const auto md0 = PositiveStaticDims(inj_mul->Inputs()[0]);
    const auto md1 = PositiveStaticDims(inj_mul->Inputs()[1]);
    if (!mul_out_dims || !md0 || !md1 || mul_out_dims->size() < 2 ||
        !CheckBroadcast(*md0, *md1, *mul_out_dims)) {
      continue;
    }
    const int32_t width = mul_out_dims->back();
    const int32_t streams = (*mul_out_dims)[mul_out_dims->size() - 2];
    int64_t rows64 = 1;
    if (!CheckedProduct(*mul_out_dims, 0, mul_out_dims->size() - 2, &rows64)) {
      continue;
    }
    if (rows64 < 1 || streams < 1 || streams > kMaxStreams || width < 1 ||
        width > kMaxWidth ||
        rows64 * streams > std::numeric_limits<int32_t>::max()) {
      continue;
    }
    const int32_t rows = static_cast<int32_t>(rows64);
    if (expected_streams > 0 &&
        (rows != expected_rows || streams != expected_streams ||
         width != expected_width)) {
      continue;
    }
    if (*add_total != rows64 * streams * width) continue;
    members.push_back(inj_mul->Get());

    for (int g_side = 0; g_side < 2; ++g_side) {
      const auto& gate_dims = g_side == 0 ? *md0 : *md1;
      const auto& sub_dims = g_side == 0 ? *md1 : *md0;
      // gate broadcasts [.., streams, 1], sub broadcasts [.., 1, width].
      if (DimFromRight(gate_dims, 0) != 1 ||
          DimFromRight(gate_dims, 1) != streams ||
          !SameLeadingRows(gate_dims, 2, *mul_out_dims, 2, rows)) {
        continue;
      }
      if (DimFromRight(sub_dims, 0) != width ||
          DimFromRight(sub_dims, 1) != 1 ||
          !SameLeadingRows(sub_dims, 2, *mul_out_dims, 2, rows)) {
        continue;
      }
      std::vector<LiteRtOp> branch_members = members;
      const litert::compiler::Tensor g_scaled = WalkBackSingleUseReshapes(
          inj_mul->Inputs()[g_side], op_order, excluded, claimed, graph_outputs,
          branch_members);
      if (!IsSingleInternalUse(g_scaled, graph_outputs)) continue;
      const auto mul2 = g_scaled.GetDefiningOp();
      if (!mul2 || mul2->Code() != kLiteRtOpCodeTflMul ||
          mul2->Inputs().size() != 2 || mul2->Outputs().size() != 1 ||
          !HasNoFusedActivation(*mul2) ||
          !IsAvailableOp(mul2->Get(), op_order, excluded, claimed)) {
        continue;
      }
      int sig_arg = -1;
      for (int k = 0; k < 2; ++k) {
        const auto c = ReadFloatScalar(mul2->Inputs()[k]);
        if (c.has_value() && *c == 2.0f &&
            !mul2->Inputs()[1 - k].HasWeights()) {
          sig_arg = 1 - k;
          break;
        }
      }
      if (sig_arg < 0) continue;
      branch_members.push_back(mul2->Get());
      const litert::compiler::Tensor sig_out =
          WalkBackSingleUseReshapes(mul2->Inputs()[sig_arg], op_order, excluded,
                                    claimed, graph_outputs, branch_members);
      if (!IsSingleInternalUse(sig_out, graph_outputs)) continue;
      const auto sig_op = sig_out.GetDefiningOp();
      if (!sig_op || sig_op->Code() != kLiteRtOpCodeTflLogistic ||
          sig_op->Inputs().size() != 1 || sig_op->Outputs().size() != 1 ||
          !IsAvailableOp(sig_op->Get(), op_order, excluded, claimed)) {
        continue;
      }
      branch_members.push_back(sig_op->Get());
      litert::compiler::Tensor logits =
          WalkBackSingleUseReshapes(sig_op->Inputs()[0], op_order, excluded,
                                    claimed, graph_outputs, branch_members);
      const auto logits_el = TotalElements(logits);
      if (logits.HasWeights() || !IsUnquantizedFloat(logits) || !logits_el ||
          *logits_el != rows64 * streams) {
        continue;
      }
      int32_t logits_stride = streams;
      int32_t logits_offset = 0;
      TryAbsorbLastAxisSlice(logits, rows, streams, logits_stride,
                             logits_offset, op_order, excluded, claimed,
                             graph_outputs, branch_members);

      const litert::compiler::Tensor h_in = WalkBackSingleUseReshapes(
          add_op.Inputs()[1 - side], op_order, excluded, claimed, graph_outputs,
          branch_members);
      if (h_in.HasWeights() || !IsUnquantizedFloat(h_in)) continue;

      const litert::compiler::Tensor sub_in = WalkBackSingleUseReshapes(
          inj_mul->Inputs()[1 - g_side], op_order, excluded, claimed,
          graph_outputs, branch_members);
      if (sub_in.HasWeights() || !IsUnquantizedFloat(sub_in)) continue;

      InjectParts result;
      result.kind = HcInjectNormKind::kSub;
      result.rows = rows;
      result.streams = streams;
      result.width = width;
      result.logits_stride = logits_stride;
      result.logits_offset = logits_offset;
      result.streams_in = h_in.Get();
      result.sub = sub_in.Get();
      result.inject_logits = logits.Get();
      result.members = std::move(branch_members);
      TryMatchMoeSharedGate(sub_in, rows, width, op_order, excluded, claimed,
                            graph_outputs, result);
      return result;
    }
  }
  return std::nullopt;
}

// Validates soundness of a candidate match:
//  - every member op is available and at or before `anchor` in `op_order`
//  - internal outputs have no external consumers and are not graph outputs
//  - external outputs (`normed_out`, `streams_out_views`) are consumed only
//    strictly after `anchor`
//  - all external input producers are outside `members` and before `anchor`.
inline bool ValidateAndDeduplicateMatch(
    HcInjectNormMatch& match,
    const std::unordered_map<LiteRtOp, size_t>& op_order,
    const std::unordered_set<LiteRtOp>& excluded,
    const std::unordered_set<LiteRtOp>& claimed,
    const std::unordered_set<LiteRtTensor>& graph_outputs,
    const std::unordered_map<LiteRtOp, litert::compiler::Op>& op_views,
    const std::unordered_map<LiteRtTensor, litert::compiler::Tensor>&
        tensor_views) {
  if (match.anchor == nullptr ||
      !IsAvailableOp(match.anchor, op_order, excluded, claimed)) {
    return false;
  }
  const size_t anchor_pos = op_order.at(match.anchor);
  std::unordered_set<LiteRtOp> inside;
  std::vector<LiteRtOp> unique_members;
  unique_members.reserve(match.members.size());
  for (LiteRtOp op : match.members) {
    if (!inside.insert(op).second) continue;
    if (!IsAvailableOp(op, op_order, excluded, claimed) ||
        op_order.at(op) > anchor_pos) {
      return false;
    }
    unique_members.push_back(op);
  }
  if (inside.count(match.anchor) == 0) return false;

  std::unordered_set<LiteRtTensor> allowed_outputs;
  if (match.normed_out != nullptr) allowed_outputs.insert(match.normed_out);
  // Keep only stream views actually consumed outside `inside` or exported.
  std::vector<LiteRtTensor> live_stream_views;
  std::unordered_set<LiteRtTensor> seen_views;
  for (LiteRtTensor t : match.streams_out_views) {
    if (!seen_views.insert(t).second) continue;
    const auto it = tensor_views.find(t);
    if (it == tensor_views.end()) return false;
    bool external = graph_outputs.count(t) != 0;
    for (const auto& use : it->second.Uses()) {
      if (inside.count(use.user.Get()) == 0) {
        external = true;
        break;
      }
    }
    if (external) {
      live_stream_views.push_back(t);
      allowed_outputs.insert(t);
    }
  }
  if (!match.has_norm && live_stream_views.empty()) return false;

  for (LiteRtOp op : unique_members) {
    const auto it = op_views.find(op);
    if (it == op_views.end()) return false;
    for (const auto& out : it->second.Outputs()) {
      const bool is_allowed = allowed_outputs.count(out.Get()) != 0;
      if (!is_allowed && graph_outputs.count(out.Get()) != 0) return false;
      for (const auto& use : out.Uses()) {
        const LiteRtOp user = use.user.Get();
        if (inside.count(user) != 0) continue;
        if (!is_allowed) return false;
        const auto pos_it = op_order.find(user);
        if (pos_it == op_order.end() || pos_it->second <= anchor_pos) {
          return false;
        }
      }
    }
  }

  for (LiteRtTensor in : {match.streams_in, match.sub, match.shared,
                          match.gate_logit, match.inject_logits, match.scale}) {
    if (in == nullptr) continue;
    const auto it = tensor_views.find(in);
    if (it == tensor_views.end()) return false;
    if (const auto def = it->second.GetDefiningOp(); def.HasValue()) {
      if (inside.count(def->Get()) != 0) return false;
      const auto pos_it = op_order.find(def->Get());
      if (pos_it == op_order.end() || pos_it->second >= anchor_pos) {
        return false;
      }
    }
  }

  match.members = std::move(unique_members);
  match.streams_out_views = std::move(live_stream_views);
  return true;
}

}  // namespace hc_inject_norm_match_internal

// Finds all non-overlapping multi-stream inject / grouped-RMSNorm subgraphs
// in `subgraph` whose ops are in `op_order` and not in `excluded_ops`.
// Pass 1 matches grouped RMS norms (each fused with an immediately preceding
// residual inject when topologically valid; standalone norm-only requires
// streams >= 2 and an explicit per-stream scale MUL so Q/K head norms are
// never hijacked). Pass 2 matches remaining standalone residual inject ADDs.
inline std::vector<HcInjectNormMatch> FindHcInjectNormMatches(
    const litert::compiler::Subgraph& subgraph,
    const std::unordered_map<LiteRtOp, size_t>& op_order,
    const std::unordered_set<LiteRtOp>& excluded_ops,
    const std::unordered_set<LiteRtTensor>& graph_outputs) {
  using namespace hc_inject_norm_match_internal;
  std::vector<HcInjectNormMatch> matches;
  std::unordered_set<LiteRtOp> claimed;

  std::unordered_map<LiteRtOp, litert::compiler::Op> op_views;
  std::unordered_map<LiteRtTensor, litert::compiler::Tensor> tensor_views;
  const auto ops = subgraph.Ops();
  for (const auto& op : ops) {
    op_views.emplace(op.Get(), op);
    for (const auto& t : op.Inputs()) tensor_views.emplace(t.Get(), t);
    for (const auto& t : op.Outputs()) tensor_views.emplace(t.Get(), t);
  }

  // Pass 1: grouped RMSNorm (+ optional preceding residual inject).
  for (const auto& op : ops) {
    if (op.Code() != kLiteRtOpCodeShloComposite ||
        !IsAvailableOp(op.Get(), op_order, excluded_ops, claimed)) {
      continue;
    }
    if (op.Inputs().empty() || op.Outputs().size() != 1) continue;
    const litert::compiler::Tensor norm_in = op.Inputs()[0];
    if (norm_in.HasWeights() || !IsUnquantizedFloat(norm_in)) continue;
    const auto in_dims = PositiveStaticDims(norm_in);
    if (!in_dims || in_dims->size() < 2) continue;
    const int32_t width = in_dims->back();
    const int32_t streams = (*in_dims)[in_dims->size() - 2];
    int64_t rows64 = 1;
    if (!CheckedProduct(*in_dims, 0, in_dims->size() - 2, &rows64)) continue;
    if (rows64 < 1 || streams < 1 || streams > kMaxStreams || width < 1 ||
        width > kMaxWidth ||
        rows64 * streams > std::numeric_limits<int32_t>::max()) {
      continue;
    }
    const int32_t rows = static_cast<int32_t>(rows64);
    const auto eps = CheckOnesRmsNorm(op, width);
    if (!eps.has_value()) continue;

    std::vector<LiteRtOp> norm_members = {op.Get()};
    LiteRtTensor normed_out = op.Outputs()[0].Get();
    LiteRtTensor scale_tensor = nullptr;
    LiteRtOp anchor = op.Get();

    // Look forward for optional [single-use RESHAPE]* -> MUL(scale_const).
    {
      std::vector<LiteRtOp> fwd_reshapes;
      litert::compiler::Tensor cur = op.Outputs()[0];
      while (IsSingleInternalUse(cur, graph_outputs)) {
        const litert::compiler::Op user = cur.Uses()[0].user;
        if (!IsAvailableOp(user.Get(), op_order, excluded_ops, claimed)) break;
        if (user.Code() == kLiteRtOpCodeTflReshape && !user.Inputs().empty() &&
            user.Outputs().size() == 1 &&
            IsUnquantizedFloat(user.Outputs()[0])) {
          const auto out_el = TotalElements(user.Outputs()[0]);
          if (!out_el || *out_el != rows64 * streams * width) break;
          fwd_reshapes.push_back(user.Get());
          cur = user.Outputs()[0];
          continue;
        }
        if (user.Code() == kLiteRtOpCodeTflMul && user.Inputs().size() == 2 &&
            user.Outputs().size() == 1 && HasNoFusedActivation(user) &&
            IsUnquantizedFloat(user.Outputs()[0])) {
          const int c_idx = user.Inputs()[0].Get() == cur.Get() ? 1 : 0;
          const litert::compiler::Tensor sc = user.Inputs()[c_idx];
          const auto out_el = TotalElements(user.Outputs()[0]);
          if (out_el && *out_el == rows64 * streams * width &&
              IsValidPostNormScale(sc, cur, streams, width)) {
            norm_members.insert(norm_members.end(), fwd_reshapes.begin(),
                                fwd_reshapes.end());
            norm_members.push_back(user.Get());
            scale_tensor = sc.Get();
            normed_out = user.Outputs()[0].Get();
            anchor = user.Get();
          }
        }
        break;
      }
    }

    // Walk backward from norm_in through RESHAPEs (even multi-use) to see if
    // a residual inject ADD feeds this norm.
    std::vector<LiteRtOp> bridge_reshapes;
    std::vector<LiteRtTensor> bridge_views;
    litert::compiler::Tensor h_cur = norm_in;
    while (true) {
      const auto def = h_cur.GetDefiningOp();
      if (!def || def->Code() != kLiteRtOpCodeTflReshape ||
          def->Inputs().empty() || def->Outputs().size() != 1 ||
          !IsAvailableOp(def->Get(), op_order, excluded_ops, claimed)) {
        break;
      }
      const litert::compiler::Tensor src = def->Inputs()[0];
      if (src.HasWeights() || !IsUnquantizedFloat(src)) break;
      const auto s_el = TotalElements(src);
      if (!s_el || *s_el != rows64 * streams * width) break;
      bridge_views.push_back(h_cur.Get());
      bridge_reshapes.push_back(def->Get());
      h_cur = src;
    }

    bool matched_fused = false;
    if (const auto def = h_cur.GetDefiningOp(); def.HasValue()) {
      auto inj = MatchInjectAtAdd(*def, rows, streams, width, op_order,
                                  excluded_ops, claimed, graph_outputs);
      if (inj.has_value()) {
        HcInjectNormMatch candidate;
        candidate.kind = inj->kind;
        candidate.has_norm = true;
        candidate.rows = rows;
        candidate.streams = streams;
        candidate.width = width;
        candidate.logits_stride = inj->logits_stride;
        candidate.logits_offset = inj->logits_offset;
        candidate.eps = *eps;
        candidate.streams_in = inj->streams_in;
        candidate.sub = inj->sub;
        candidate.shared = inj->shared;
        candidate.gate_logit = inj->gate_logit;
        candidate.inject_logits = inj->inject_logits;
        candidate.scale = scale_tensor;
        candidate.normed_out = normed_out;
        candidate.anchor = anchor;
        candidate.streams_out_views = bridge_views;
        candidate.streams_out_views.push_back(h_cur.Get());
        candidate.members = norm_members;
        candidate.members.insert(candidate.members.end(),
                                 bridge_reshapes.begin(),
                                 bridge_reshapes.end());
        candidate.members.insert(candidate.members.end(), inj->members.begin(),
                                 inj->members.end());
        if (ValidateAndDeduplicateMatch(candidate, op_order, excluded_ops,
                                        claimed, graph_outputs, op_views,
                                        tensor_views)) {
          claimed.insert(candidate.members.begin(), candidate.members.end());
          matches.push_back(std::move(candidate));
          matched_fused = true;
        }
      }
    }

    if (matched_fused) continue;

    // Standalone norm-only: require streams >= 2 and an explicit per-stream
    // post-norm scale MUL ([streams, width] or [streams * width]) so plain
    // single-stream norms and Q/K head norms (which may have scalar scaling)
    // are never hijacked.
    if (streams < 2 || scale_tensor == nullptr) continue;
    const auto scale_it = tensor_views.find(scale_tensor);
    const auto scale_el = scale_it != tensor_views.end()
                              ? TotalElements(scale_it->second)
                              : std::nullopt;
    if (!scale_el || *scale_el != static_cast<int64_t>(streams) * width) {
      continue;
    }
    std::vector<LiteRtOp> in_reshapes;
    const litert::compiler::Tensor streams_in = WalkBackSingleUseReshapes(
        norm_in, op_order, excluded_ops, claimed, graph_outputs, in_reshapes);
    HcInjectNormMatch candidate;
    candidate.kind = HcInjectNormKind::kNone;
    candidate.has_norm = true;
    candidate.rows = rows;
    candidate.streams = streams;
    candidate.width = width;
    candidate.eps = *eps;
    candidate.streams_in = streams_in.Get();
    candidate.scale = scale_tensor;
    candidate.normed_out = normed_out;
    candidate.anchor = anchor;
    candidate.members = std::move(norm_members);
    candidate.members.insert(candidate.members.end(), in_reshapes.begin(),
                             in_reshapes.end());
    if (ValidateAndDeduplicateMatch(candidate, op_order, excluded_ops, claimed,
                                    graph_outputs, op_views, tensor_views)) {
      claimed.insert(candidate.members.begin(), candidate.members.end());
      matches.push_back(std::move(candidate));
    }
  }

  // Pass 2: remaining standalone residual inject ADDs (e.g. last layer or
  // boundaries where H' is consumed before a norm).
  for (const auto& op : ops) {
    if (op.Code() != kLiteRtOpCodeTflAdd ||
        !IsAvailableOp(op.Get(), op_order, excluded_ops, claimed)) {
      continue;
    }
    auto inj = MatchInjectAtAdd(op, /*expected_rows=*/0, /*expected_streams=*/0,
                                /*expected_width=*/0, op_order, excluded_ops,
                                claimed, graph_outputs);
    if (!inj.has_value()) continue;
    HcInjectNormMatch candidate;
    candidate.kind = inj->kind;
    candidate.has_norm = false;
    candidate.rows = inj->rows;
    candidate.streams = inj->streams;
    candidate.width = inj->width;
    candidate.logits_stride = inj->logits_stride;
    candidate.logits_offset = inj->logits_offset;
    candidate.streams_in = inj->streams_in;
    candidate.sub = inj->sub;
    candidate.shared = inj->shared;
    candidate.gate_logit = inj->gate_logit;
    candidate.inject_logits = inj->inject_logits;
    candidate.streams_out_views = {op.Outputs()[0].Get()};
    candidate.anchor = op.Get();
    candidate.members = std::move(inj->members);
    if (ValidateAndDeduplicateMatch(candidate, op_order, excluded_ops, claimed,
                                    graph_outputs, op_views, tensor_views)) {
      claimed.insert(candidate.members.begin(), candidate.members.end());
      matches.push_back(std::move(candidate));
    }
  }

  return matches;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_HC_INJECT_NORM_MATCH_H_
