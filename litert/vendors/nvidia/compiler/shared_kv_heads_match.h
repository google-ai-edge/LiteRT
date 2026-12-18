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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_SHARED_KV_HEADS_MATCH_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_SHARED_KV_HEADS_MATCH_H_

// Pure host matcher (no TensorRT/CUDA dependency) for shared-KV attention head
// subgraphs (Gemma 4 26B-A4B's global attention layers in decode and MTP
// verify steps) lowered to LiteRtNvidiaQkvNormRope with shared_kv = 1:
//   qkv  = [.., n, (H + G) * D]
//   q4   = RESHAPE(SLICE(qkv, last axis begin 0,     size H * D)) -> [1, n, H, D]
//   k4   = RESHAPE(SLICE(qkv, last axis begin H * D, size G * D)) -> [1, n, G, D]
//   q    = odml.rope(LAYOUT(odml.rms_norm(q4, q_scale)), positions) -> [1, H, n, D]
//   k    = odml.rope(LAYOUT(odml.rms_norm(k4, k_scale)), positions) -> [1, G, n, D]
//   v    =           LAYOUT(odml.rms_norm(k4, ones))                -> [1, G, n, D]

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/compiler/cc/litert_op_options.h"

namespace litert::nvidia {

// The most tokens of a step the shared-KV heads plugin takes: decode and MTP
// verify steps.
inline constexpr int32_t kSharedKvHeadsMaxTokens = 8;

struct SharedKvHeads {
  litert::compiler::Tensor qkv;        // [.., tokens, (heads + kv_heads) * depth], float
  litert::compiler::Tensor positions;  // INT32, tokens values: both ropes' input 1 (one tensor)
  litert::compiler::Tensor q_scale;    // FP32 constant [depth]: the query norm's input 1
  litert::compiler::Tensor k_scale;    // FP32 constant [depth]: the key norm's input 1
  litert::compiler::Tensor q;          // the query rope's output  [1, heads,    tokens, depth]
  litert::compiler::Tensor k;          // the key rope's output    [1, kv_heads, tokens, depth]
  litert::compiler::Tensor v;          // the value norm, laid out [1, kv_heads, tokens, depth]
  int32_t tokens = 0, heads = 0, kv_heads = 0, depth = 0, rotary = 0;
  float epsilon = 0.0f, min_timescale = 1.0f, max_timescale = 10000.0f;
  LiteRtOp rope_q = nullptr, rope_k = nullptr;
  std::vector<LiteRtOp> members;       // every op the plugin replaces, both ropes included
};

namespace shared_kv_heads_match_internal {

inline constexpr int32_t kMaxDepth = 1024;
inline constexpr int kMaxSingleTokenLayoutOps = 4;

inline std::nullopt_t Decline(const char** decline, const char* reason) {
  if (decline != nullptr) *decline = reason;
  return std::nullopt;
}

inline bool IsFloatLike(litert::ElementType type) {
  return type == litert::ElementType::Float32 ||
         type == litert::ElementType::Float16 ||
         type == litert::ElementType::BFloat16;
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

inline bool HasShape(const litert::compiler::Tensor& t,
                     std::initializer_list<int32_t> expected) {
  const auto dims = PositiveStaticDims(t);
  if (!dims || dims->size() != expected.size()) return false;
  size_t i = 0;
  for (int32_t d : expected) {
    if ((*dims)[i++] != d) return false;
  }
  return true;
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

inline bool IsCompositeNamed(const litert::compiler::Op& op,
                             const char* expected) {
  const auto name = CompositeName(op);
  return name.has_value() && std::strcmp(*name, expected) == 0;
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

inline bool IsSingleInternalTensor(const litert::compiler::Tensor& t) {
  return !t.IsSubgraphOutput() && t.Uses().size() == 1;
}

struct ParsedRope {
  int32_t heads = 0;
  int32_t tokens = 0;
  int32_t depth = 0;
  int32_t rotary = 0;
  float min_timescale = 1.0f;
  float max_timescale = 10000.0f;
  float proportion = 1.0f;
};

inline std::optional<ParsedRope> ParseRope(const litert::compiler::Op& rope,
                                           const char** decline) {
  if (!IsCompositeNamed(rope, "odml.rope")) {
    return Decline(decline, "op is not an odml.rope composite");
  }
  if (rope.Inputs().size() != 2 || rope.Outputs().size() != 1) {
    return Decline(decline, "odml.rope does not have two inputs and one output");
  }
  const litert::compiler::Tensor in0 = rope.Inputs()[0];
  const litert::compiler::Tensor pos = rope.Inputs()[1];
  const litert::compiler::Tensor out0 = rope.Outputs()[0];
  if (in0.HasWeights() || !IsUnquantizedFloat(in0) ||
      !IsUnquantizedFloat(out0)) {
    return Decline(decline, "odml.rope input/output is not unquantized float");
  }
  const auto in_dims = PositiveStaticDims(in0);
  const auto out_dims = PositiveStaticDims(out0);
  if (!in_dims || !out_dims || in_dims->size() != 4 || *in_dims != *out_dims ||
      (*in_dims)[0] != 1) {
    return Decline(decline, "odml.rope shape is not [1, heads, tokens, depth]");
  }
  ParsedRope parsed;
  parsed.heads = (*in_dims)[1];
  parsed.tokens = (*in_dims)[2];
  parsed.depth = (*in_dims)[3];
  if (parsed.tokens < 1 || parsed.tokens > kSharedKvHeadsMaxTokens) {
    return Decline(decline, "odml.rope token count exceeds shared-KV limit");
  }
  if (parsed.depth < 2 || parsed.depth > kMaxDepth || parsed.depth % 2 != 0) {
    return Decline(decline, "odml.rope head depth is unsupported");
  }
  if (pos.ElementType() != litert::ElementType::Int32 ||
      pos.QTypeId() != kLiteRtQuantizationNone) {
    return Decline(decline, "odml.rope positions is not unquantized int32");
  }
  const auto pos_elems = TotalElements(pos);
  if (!pos_elems || *pos_elems != parsed.tokens) {
    return Decline(decline,
                   "odml.rope positions element count does not match tokens");
  }
  litert::compiler::CompositeOptions options;
  if (options.InitFromOp(rope.ctx(), rope.Get()) != kLiteRtStatusOk) {
    return Decline(decline, "odml.rope composite attributes are invalid");
  }
  if (options.attributes_map.has_value()) {
    const auto& map = options.attributes_map.value();
    if (!map["min_timescale"].IsNull()) {
      parsed.min_timescale = map["min_timescale"].AsFloat();
    }
    if (!map["max_timescale"].IsNull()) {
      parsed.max_timescale = map["max_timescale"].AsFloat();
    }
    if (!map["proportion"].IsNull()) {
      parsed.proportion = map["proportion"].AsFloat();
    }
  }
  if (!std::isfinite(parsed.min_timescale) ||
      !std::isfinite(parsed.max_timescale) ||
      !std::isfinite(parsed.proportion) || !(parsed.min_timescale > 0.0f) ||
      !(parsed.max_timescale >= parsed.min_timescale) ||
      !(parsed.proportion > 0.0f) || parsed.proportion > 1.0f) {
    return Decline(decline, "odml.rope attributes are out of range");
  }
  parsed.rotary = static_cast<int32_t>(
      std::lround(static_cast<double>(parsed.depth) * parsed.proportion));
  parsed.rotary -= parsed.rotary % 2;
  const int32_t ref_rotary =
      2 * static_cast<int32_t>(static_cast<double>(parsed.depth / 2) *
                               static_cast<double>(parsed.proportion));
  if (parsed.rotary != ref_rotary) {
    return Decline(decline,
                   "odml.rope proportion disagrees between rounding and "
                   "truncation");
  }
  if (parsed.rotary < 0 || parsed.rotary > parsed.depth) {
    return Decline(decline, "odml.rope rotary dimension is out of range");
  }
  return parsed;
}

struct ParsedRmsNorm {
  litert::compiler::Tensor scale;
  float epsilon = 1e-6f;
  bool all_ones = false;
};

inline std::optional<ParsedRmsNorm> ParseRmsNorm(
    const litert::compiler::Op& norm, int32_t tokens, int32_t heads,
    int32_t depth, const char** decline) {
  if (!IsCompositeNamed(norm, "odml.rms_norm") || norm.Inputs().size() != 2 ||
      norm.Outputs().size() != 1) {
    return Decline(decline,
                   "head norm is not a two-input odml.rms_norm composite");
  }
  const litert::compiler::Tensor x = norm.Inputs()[0];
  const litert::compiler::Tensor w = norm.Inputs()[1];
  const litert::compiler::Tensor y = norm.Outputs()[0];
  if (x.HasWeights() || !IsUnquantizedFloat(x) || !IsUnquantizedFloat(y) ||
      !HasShape(x, {1, tokens, heads, depth}) ||
      !HasShape(y, {1, tokens, heads, depth})) {
    return Decline(decline, "odml.rms_norm tensor type or shape mismatch");
  }
  if (!w.HasWeights() || w.GetDefiningOp().HasValue() ||
      w.ElementType() != litert::ElementType::Float32 ||
      w.QTypeId() != kLiteRtQuantizationNone) {
    return Decline(decline,
                   "odml.rms_norm scale is not an unquantized FP32 constant");
  }
  const auto w_elems = TotalElements(w);
  const auto bytes = w.Weights().Bytes();
  if (!w_elems || *w_elems != depth ||
      bytes.size() != static_cast<size_t>(depth) * sizeof(float)) {
    return Decline(decline, "odml.rms_norm scale does not have depth values");
  }
  bool all_ones = true;
  for (int32_t i = 0; i < depth; ++i) {
    float v = 0.0f;
    std::memcpy(&v, bytes.data() + static_cast<size_t>(i) * sizeof(float),
                sizeof(float));
    if (v != 1.0f) {
      all_ones = false;
      break;
    }
  }
  float eps = 1e-6f;
  litert::compiler::CompositeOptions options;
  if (options.InitFromOp(norm.ctx(), norm.Get()) != kLiteRtStatusOk) {
    return Decline(decline, "odml.rms_norm composite attributes are invalid");
  }
  if (options.attributes_map.has_value() &&
      !options.attributes_map.value()["epsilon"].IsNull()) {
    eps = options.attributes_map.value()["epsilon"].AsFloat();
  }
  if (!std::isfinite(eps) || eps < 0.0f) {
    return Decline(decline, "odml.rms_norm epsilon is invalid");
  }
  return ParsedRmsNorm{w, eps, all_ones};
}

inline bool IsTranspose0213(const litert::compiler::Op& op) {
  if (op.Code() != kLiteRtOpCodeTflTranspose || op.Inputs().size() != 2 ||
      op.Outputs().size() != 1) {
    return false;
  }
  const auto perm = ReadIntVector(op.Inputs()[1]);
  if (!perm || perm->size() != 4) return false;
  return (*perm)[0] == 0 && (*perm)[1] == 2 && (*perm)[2] == 1 &&
         (*perm)[3] == 3;
}

inline bool IsSingleTokenLayoutOp(const litert::compiler::Op& op,
                                  int64_t expected_elements) {
  if (op.Outputs().size() != 1) return false;
  if (op.Code() == kLiteRtOpCodeTflReshape) {
    if (op.Inputs().empty()) return false;
    const litert::compiler::Tensor src = op.Inputs()[0];
    const litert::compiler::Tensor dst = op.Outputs()[0];
    if (src.HasWeights() || !IsUnquantizedFloat(src) ||
        !IsUnquantizedFloat(dst)) {
      return false;
    }
    const auto s_el = TotalElements(src);
    const auto d_el = TotalElements(dst);
    return s_el && d_el && *s_el == expected_elements &&
           *d_el == expected_elements;
  }
  if (IsTranspose0213(op)) {
    const litert::compiler::Tensor src = op.Inputs()[0];
    const litert::compiler::Tensor dst = op.Outputs()[0];
    if (src.HasWeights() || !IsUnquantizedFloat(src) ||
        !IsUnquantizedFloat(dst)) {
      return false;
    }
    const auto s_dims = PositiveStaticDims(src);
    const auto d_dims = PositiveStaticDims(dst);
    const auto s_el = TotalElements(src);
    // Swapping axes 1 and 2 preserves element order if and only if at least
    // one of the two swapped axes has size 1.
    return s_dims && d_dims && s_dims->size() == 4 && d_dims->size() == 4 &&
           s_el && *s_el == expected_elements &&
           ((*s_dims)[1] == 1 || (*s_dims)[2] == 1) &&
           (*d_dims)[0] == (*s_dims)[0] && (*d_dims)[1] == (*s_dims)[2] &&
           (*d_dims)[2] == (*s_dims)[1] && (*d_dims)[3] == (*s_dims)[3];
  }
  return false;
}

inline bool IsMultiTokenLayoutOp(const litert::compiler::Op& op, int32_t tokens,
                                 int32_t heads, int32_t depth) {
  if (!IsTranspose0213(op)) return false;
  const litert::compiler::Tensor src = op.Inputs()[0];
  const litert::compiler::Tensor dst = op.Outputs()[0];
  return !src.HasWeights() && IsUnquantizedFloat(src) &&
         IsUnquantizedFloat(dst) && HasShape(src, {1, tokens, heads, depth}) &&
         HasShape(dst, {1, heads, tokens, depth});
}

// Walks backward across LAYOUT from `rope.Inputs()[0]` ([1, heads, tokens, D])
// to the defining odml.rms_norm.
inline std::optional<litert::compiler::Op> WalkLayoutBackwardToNorm(
    const litert::compiler::Tensor& rope_input, int32_t tokens, int32_t heads,
    int32_t depth, const char** decline) {
  if (!IsSingleInternalTensor(rope_input)) {
    return Decline(decline,
                   "rope input has external reader or is a subgraph output");
  }
  if (tokens > 1) {
    const auto def = rope_input.GetDefiningOp();
    if (!def || !IsMultiTokenLayoutOp(*def, tokens, heads, depth)) {
      return Decline(decline,
                     "multi-token layout behind rope is not TRANSPOSE{0,2,1,3}");
    }
    const litert::compiler::Tensor norm_out = def->Inputs()[0];
    if (!IsSingleInternalTensor(norm_out)) {
      return Decline(decline,
                     "norm output has external reader or is a subgraph output");
    }
    const auto norm = norm_out.GetDefiningOp();
    if (!norm || !IsCompositeNamed(*norm, "odml.rms_norm")) {
      return Decline(decline, "layout behind rope does not follow odml.rms_norm");
    }
    return *norm;
  }

  const int64_t expected_elements = static_cast<int64_t>(heads) * depth;
  litert::compiler::Tensor cur = rope_input;
  for (int step = 0; step < kMaxSingleTokenLayoutOps; ++step) {
    if (!IsSingleInternalTensor(cur)) {
      return Decline(
          decline,
          "layout intermediate has external reader or is a subgraph output");
    }
    const auto def = cur.GetDefiningOp();
    if (!def) {
      return Decline(decline, "layout behind rope has no defining op");
    }
    if (step > 0 && IsCompositeNamed(*def, "odml.rms_norm")) {
      return *def;
    }
    if (!IsSingleTokenLayoutOp(*def, expected_elements)) {
      return Decline(decline,
                     "single-token layout behind rope is not RESHAPE or "
                     "TRANSPOSE{0,2,1,3}");
    }
    cur = def->Inputs()[0];
  }
  if (!IsSingleInternalTensor(cur)) {
    return Decline(decline,
                   "norm output has external reader or is a subgraph output");
  }
  const auto norm = cur.GetDefiningOp();
  if (!norm || !IsCompositeNamed(*norm, "odml.rms_norm")) {
    return Decline(decline,
                   "layout chain behind rope exceeds four ops or misses "
                   "odml.rms_norm");
  }
  return *norm;
}

// Walks forward across LAYOUT from `norm_out` ([1, tokens, heads, D]) to an
// odml.rope op, collecting the layout ops into `layout_ops`.
inline std::optional<litert::compiler::Op> WalkLayoutForwardToRope(
    const litert::compiler::Tensor& norm_out, int32_t tokens, int32_t heads,
    int32_t depth, std::vector<LiteRtOp>& layout_ops, const char** decline) {
  if (!IsSingleInternalTensor(norm_out)) {
    return Decline(decline,
                   "norm output has external reader or is a subgraph output");
  }
  if (tokens > 1) {
    const auto use = norm_out.Uses()[0];
    if (use.user_arg_ind != 0 ||
        !IsMultiTokenLayoutOp(use.user, tokens, heads, depth)) {
      return Decline(decline,
                     "multi-token layout after norm is not TRANSPOSE{0,2,1,3}");
    }
    layout_ops.push_back(use.user.Get());
    const litert::compiler::Tensor rope_in = use.user.Outputs()[0];
    if (!IsSingleInternalTensor(rope_in)) {
      return Decline(decline,
                     "layout output has external reader or is a subgraph output");
    }
    const auto rope_use = rope_in.Uses()[0];
    if (rope_use.user_arg_ind != 0 ||
        !IsCompositeNamed(rope_use.user, "odml.rope")) {
      return Decline(decline, "layout after norm does not feed odml.rope");
    }
    return rope_use.user;
  }

  const int64_t expected_elements = static_cast<int64_t>(heads) * depth;
  litert::compiler::Tensor cur = norm_out;
  for (int step = 0; step < kMaxSingleTokenLayoutOps; ++step) {
    if (!IsSingleInternalTensor(cur)) {
      return Decline(
          decline,
          "layout intermediate has external reader or is a subgraph output");
    }
    const auto use = cur.Uses()[0];
    if (use.user_arg_ind != 0) {
      return Decline(decline, "layout op reads head tensor at nonzero operand");
    }
    if (step > 0 && IsCompositeNamed(use.user, "odml.rope")) {
      return use.user;
    }
    if (!IsSingleTokenLayoutOp(use.user, expected_elements)) {
      return Decline(decline,
                     "single-token layout after norm is not RESHAPE or "
                     "TRANSPOSE{0,2,1,3}");
    }
    layout_ops.push_back(use.user.Get());
    cur = use.user.Outputs()[0];
  }
  if (!IsSingleInternalTensor(cur)) {
    return Decline(decline,
                   "layout output has external reader or is a subgraph output");
  }
  const auto rope_use = cur.Uses()[0];
  if (rope_use.user_arg_ind != 0 ||
      !IsCompositeNamed(rope_use.user, "odml.rope")) {
    return Decline(decline,
                   "layout chain after norm exceeds four ops or misses "
                   "odml.rope");
  }
  return rope_use.user;
}

// Walks forward across LAYOUT from `v_norm_out` ([1, tokens, kv_heads, D]) to
// `v` ([1, kv_heads, tokens, D]), collecting the layout ops into `layout_ops`.
inline std::optional<litert::compiler::Tensor> WalkLayoutForwardToV(
    const litert::compiler::Tensor& v_norm_out, int32_t tokens,
    int32_t kv_heads, int32_t depth, std::vector<LiteRtOp>& layout_ops,
    const char** decline) {
  if (!IsSingleInternalTensor(v_norm_out)) {
    return Decline(
        decline,
        "value norm output has external reader or is a subgraph output");
  }
  if (tokens > 1) {
    const auto use = v_norm_out.Uses()[0];
    if (use.user_arg_ind != 0 ||
        !IsMultiTokenLayoutOp(use.user, tokens, kv_heads, depth)) {
      return Decline(
          decline,
          "multi-token layout after value norm is not TRANSPOSE{0,2,1,3}");
    }
    layout_ops.push_back(use.user.Get());
    return use.user.Outputs()[0];
  }

  const int64_t expected_elements = static_cast<int64_t>(kv_heads) * depth;
  litert::compiler::Tensor cur = v_norm_out;
  for (int step = 0; step < kMaxSingleTokenLayoutOps; ++step) {
    if (!IsSingleInternalTensor(cur)) {
      return Decline(
          decline,
          "value layout intermediate has external reader or is a subgraph "
          "output");
    }
    const auto use = cur.Uses()[0];
    if (use.user_arg_ind != 0 ||
        !IsSingleTokenLayoutOp(use.user, expected_elements)) {
      return Decline(decline,
                     "single-token layout after value norm is not RESHAPE or "
                     "TRANSPOSE{0,2,1,3}");
    }
    layout_ops.push_back(use.user.Get());
    cur = use.user.Outputs()[0];
    if (HasShape(cur, {1, kv_heads, 1, depth})) {
      return cur;
    }
  }
  return Decline(decline,
                 "value layout did not produce [1, kv_heads, 1, depth] within "
                 "four ops");
}

struct ParsedSlice {
  litert::compiler::Tensor qkv;
  int32_t last_begin = 0;
  int32_t last_size = 0;
  int32_t qkv_width = 0;
};

// Validates a TFL_SLICE on the last axis of `qkv` whose leading dims multiply
// to `tokens`, with begin=0 and size=full (or -1) on every leading axis.
inline std::optional<ParsedSlice> ParseLastAxisSlice(
    const litert::compiler::Op& slice, int32_t tokens, int32_t expected_size,
    const char** decline) {
  if (slice.Code() != kLiteRtOpCodeTflSlice || slice.Inputs().size() != 3 ||
      slice.Outputs().size() != 1) {
    return Decline(decline, "head reshape input is not a TFL_SLICE");
  }
  const litert::compiler::Tensor qkv = slice.Inputs()[0];
  const litert::compiler::Tensor out = slice.Outputs()[0];
  if (qkv.HasWeights() || !IsUnquantizedFloat(qkv) ||
      !IsUnquantizedFloat(out)) {
    return Decline(decline, "SLICE input/output is not unquantized float");
  }
  const auto qkv_dims = PositiveStaticDims(qkv);
  const auto out_dims = PositiveStaticDims(out);
  if (!qkv_dims || !out_dims || qkv_dims->size() < 2 ||
      out_dims->size() != qkv_dims->size()) {
    return Decline(decline, "SLICE tensor rank or static shape is invalid");
  }
  const auto begins = ReadIntVector(slice.Inputs()[1]);
  const auto sizes = ReadIntVector(slice.Inputs()[2]);
  if (!begins || !sizes || begins->size() != qkv_dims->size() ||
      sizes->size() != qkv_dims->size()) {
    return Decline(decline, "SLICE begins/sizes are not constant vectors");
  }
  const size_t rank = qkv_dims->size();
  int64_t leading_prod = 1;
  if (!CheckedProduct(*qkv_dims, 0, rank - 1, &leading_prod) ||
      leading_prod != tokens) {
    return Decline(decline,
                   "qkv leading dimensions do not multiply to token count");
  }
  for (size_t i = 0; i + 1 < rank; ++i) {
    if ((*begins)[i] != 0 ||
        ((*sizes)[i] != (*qkv_dims)[i] && (*sizes)[i] != -1) ||
        (*out_dims)[i] != (*qkv_dims)[i]) {
      return Decline(decline, "SLICE is not full-extent on leading axes");
    }
  }
  const int32_t last_begin = (*begins)[rank - 1];
  const int32_t last_size = (*sizes)[rank - 1];
  const int32_t qkv_width = (*qkv_dims)[rank - 1];
  if (last_begin < 0 || last_size != expected_size ||
      (*out_dims)[rank - 1] != expected_size ||
      static_cast<int64_t>(last_begin) + last_size > qkv_width) {
    return Decline(decline,
                   "SLICE last-axis begin/size does not match head width");
  }
  return ParsedSlice{qkv, last_begin, last_size, qkv_width};
}

}  // namespace shared_kv_heads_match_internal

// The shared-KV heads that the odml.rope `rope` belongs to, as its query rope
// or its key rope: the same result from either. nullopt, and *decline (when
// given) a static string, for anything else.
inline std::optional<SharedKvHeads> MatchSharedKvHeads(
    const litert::compiler::Op& rope, const char** decline = nullptr) {
  namespace detail = shared_kv_heads_match_internal;

  // Condition 1, 2, 10 on the starting rope.
  const auto start_rope = detail::ParseRope(rope, decline);
  if (!start_rope.has_value()) return std::nullopt;
  const int32_t tokens = start_rope->tokens;
  const int32_t depth = start_rope->depth;

  // Condition 3: walk back LAYOUT -> odml.rms_norm -> RESHAPE -> SLICE.
  const auto start_norm = detail::WalkLayoutBackwardToNorm(
      rope.Inputs()[0], tokens, start_rope->heads, depth, decline);
  if (!start_norm.has_value()) return std::nullopt;
  if (!detail::ParseRmsNorm(*start_norm, tokens, start_rope->heads, depth,
                            decline)
           .has_value()) {
    return std::nullopt;
  }
  const litert::compiler::Tensor start_norm_in = start_norm->Inputs()[0];
  const auto start_reshape = start_norm_in.GetDefiningOp();
  if (!start_reshape || start_reshape->Code() != kLiteRtOpCodeTflReshape ||
      start_reshape->Inputs().empty() || start_reshape->Outputs().size() != 1) {
    return detail::Decline(decline, "head norm does not follow a RESHAPE");
  }
  const litert::compiler::Tensor start_slice_out = start_reshape->Inputs()[0];
  if (!detail::IsSingleInternalTensor(start_slice_out)) {
    return detail::Decline(
        decline, "SLICE output has external reader or is a subgraph output");
  }
  const auto start_slice = start_slice_out.GetDefiningOp();
  if (!start_slice) {
    return detail::Decline(decline, "RESHAPE input has no defining op");
  }

  // Condition 4: validate starting SLICE and determine whether `rope` is Q or K.
  const auto start_slice_info = detail::ParseLastAxisSlice(
      *start_slice, tokens, start_rope->heads * depth, decline);
  if (!start_slice_info.has_value()) return std::nullopt;

  const litert::compiler::Tensor qkv = start_slice_info->qkv;
  const int32_t qkv_width = start_slice_info->qkv_width;
  int32_t heads = 0;
  int32_t kv_heads = 0;
  const bool started_at_q = start_slice_info->last_begin == 0;
  if (started_at_q) {
    heads = start_rope->heads;
    const int32_t rem = qkv_width - heads * depth;
    if (rem <= 0 || rem % depth != 0) {
      return detail::Decline(
          decline, "qkv width is not (heads + kv_heads) * depth");
    }
    kv_heads = rem / depth;
  } else {
    kv_heads = start_rope->heads;
    if (start_slice_info->last_begin % depth != 0) {
      return detail::Decline(decline,
                             "key SLICE begin is not a multiple of depth");
    }
    heads = start_slice_info->last_begin / depth;
    if (heads < 1 ||
        static_cast<int64_t>(heads + kv_heads) * depth != qkv_width) {
      return detail::Decline(
          decline, "key SLICE begin/size does not fill (heads + kv_heads) * depth");
    }
  }

  // Condition 5: qkv has exactly two readers: the two SLICEs.
  const auto qkv_uses = qkv.Uses();
  if (qkv_uses.size() != 2) {
    return detail::Decline(decline, "qkv does not have exactly two readers");
  }
  std::optional<litert::compiler::Op> other_slice;
  for (const auto& use : qkv_uses) {
    if (use.user_arg_ind != 0) {
      return detail::Decline(decline, "qkv reader uses qkv at nonzero operand");
    }
    if (use.user.Get() != start_slice->Get()) {
      other_slice = use.user;
    }
  }
  if (!other_slice.has_value()) {
    return detail::Decline(decline, "qkv does not have two distinct SLICEs");
  }

  const litert::compiler::Op slice_q = started_at_q ? *start_slice : *other_slice;
  const litert::compiler::Op slice_k = started_at_q ? *other_slice : *start_slice;

  // Validate both SLICEs canonically (symmetry between starting at Q or K).
  const auto slice_q_info =
      detail::ParseLastAxisSlice(slice_q, tokens, heads * depth, decline);
  if (!slice_q_info.has_value() || slice_q_info->last_begin != 0) {
    return detail::Decline(decline, "query SLICE is not at (0, heads * depth)");
  }
  const auto slice_k_info =
      detail::ParseLastAxisSlice(slice_k, tokens, kv_heads * depth, decline);
  if (!slice_k_info.has_value() || slice_k_info->last_begin != heads * depth) {
    return detail::Decline(
        decline, "key SLICE is not at (heads * depth, kv_heads * depth)");
  }

  // Walk Q branch forward canonically from slice_q.
  const litert::compiler::Tensor slice_q_out = slice_q.Outputs()[0];
  if (!detail::IsSingleInternalTensor(slice_q_out)) {
    return detail::Decline(
        decline,
        "query SLICE output has external reader or is a subgraph output");
  }
  const auto q_reshape_use = slice_q_out.Uses()[0];
  if (q_reshape_use.user_arg_ind != 0 ||
      q_reshape_use.user.Code() != kLiteRtOpCodeTflReshape ||
      q_reshape_use.user.Outputs().size() != 1) {
    return detail::Decline(decline, "query SLICE does not feed a RESHAPE");
  }
  const litert::compiler::Op reshape_q = q_reshape_use.user;
  const litert::compiler::Tensor q4 = reshape_q.Outputs()[0];
  if (!detail::IsSingleInternalTensor(q4) ||
      !detail::IsUnquantizedFloat(q4) ||
      !detail::HasShape(q4, {1, tokens, heads, depth})) {
    return detail::Decline(
        decline,
        "q4 has wrong shape, external reader, or is a subgraph output");
  }
  const auto q_norm_use = q4.Uses()[0];
  if (q_norm_use.user_arg_ind != 0) {
    return detail::Decline(decline, "q4 is not operand 0 of query norm");
  }
  const litert::compiler::Op norm_q = q_norm_use.user;
  const auto parsed_norm_q =
      detail::ParseRmsNorm(norm_q, tokens, heads, depth, decline);
  if (!parsed_norm_q.has_value()) return std::nullopt;
  std::vector<LiteRtOp> layout_q_ops;
  const auto rope_q_op = detail::WalkLayoutForwardToRope(
      norm_q.Outputs()[0], tokens, heads, depth, layout_q_ops, decline);
  if (!rope_q_op.has_value()) return std::nullopt;
  const auto parsed_rope_q = detail::ParseRope(*rope_q_op, decline);
  if (!parsed_rope_q.has_value() || parsed_rope_q->heads != heads ||
      parsed_rope_q->tokens != tokens || parsed_rope_q->depth != depth) {
    return detail::Decline(decline, "query odml.rope shape mismatch");
  }

  // Walk K and V branches forward canonically from slice_k -> reshape_k -> k4.
  const litert::compiler::Tensor slice_k_out = slice_k.Outputs()[0];
  if (!detail::IsSingleInternalTensor(slice_k_out)) {
    return detail::Decline(
        decline,
        "key SLICE output has external reader or is a subgraph output");
  }
  const auto k_reshape_use = slice_k_out.Uses()[0];
  if (k_reshape_use.user_arg_ind != 0 ||
      k_reshape_use.user.Code() != kLiteRtOpCodeTflReshape ||
      k_reshape_use.user.Outputs().size() != 1) {
    return detail::Decline(decline, "key SLICE does not feed a RESHAPE");
  }
  const litert::compiler::Op reshape_k = k_reshape_use.user;
  const litert::compiler::Tensor k4 = reshape_k.Outputs()[0];
  if (k4.IsSubgraphOutput() || !detail::IsUnquantizedFloat(k4) ||
      !detail::HasShape(k4, {1, tokens, kv_heads, depth})) {
    return detail::Decline(decline, "k4 has wrong shape or is a subgraph output");
  }

  // Condition 6: k4 has exactly two readers, both odml.rms_norm (K and V).
  const auto k4_uses = k4.Uses();
  if (k4_uses.size() != 2) {
    return detail::Decline(decline, "k4 does not have exactly two readers");
  }
  if (k4_uses[0].user_arg_ind != 0 || k4_uses[1].user_arg_ind != 0 ||
      k4_uses[0].user.Get() == k4_uses[1].user.Get()) {
    return detail::Decline(
        decline, "k4 readers are not two distinct ops at operand 0");
  }
  const litert::compiler::Op k4_norms[2] = {k4_uses[0].user, k4_uses[1].user};
  std::optional<detail::ParsedRmsNorm> parsed_k4_norms[2];
  for (int i = 0; i < 2; ++i) {
    parsed_k4_norms[i] =
        detail::ParseRmsNorm(k4_norms[i], tokens, kv_heads, depth, decline);
    if (!parsed_k4_norms[i].has_value()) {
      return detail::Decline(decline,
                             "k4 reader is not a valid odml.rms_norm");
    }
  }

  // Determine which k4 norm leads to the key rope and which to v.
  std::vector<LiteRtOp> candidate_k_layout[2];
  std::optional<litert::compiler::Op> candidate_rope[2];
  const char* ignore_decline = nullptr;
  for (int i = 0; i < 2; ++i) {
    candidate_rope[i] = detail::WalkLayoutForwardToRope(
        k4_norms[i].Outputs()[0], tokens, kv_heads, depth,
        candidate_k_layout[i], &ignore_decline);
  }
  int k_idx = -1;
  if (candidate_rope[0].has_value() && !candidate_rope[1].has_value()) {
    k_idx = 0;
  } else if (!candidate_rope[0].has_value() && candidate_rope[1].has_value()) {
    k_idx = 1;
  } else if (candidate_rope[0].has_value() && candidate_rope[1].has_value()) {
    return detail::Decline(decline, "both k4 norms lead to odml.rope");
  } else {
    return detail::Decline(decline, "neither k4 norm leads to odml.rope");
  }
  const int v_idx = 1 - k_idx;
  const litert::compiler::Op norm_k = k4_norms[k_idx];
  const litert::compiler::Op norm_v = k4_norms[v_idx];
  const detail::ParsedRmsNorm& parsed_norm_k = *parsed_k4_norms[k_idx];
  const detail::ParsedRmsNorm& parsed_norm_v = *parsed_k4_norms[v_idx];
  const litert::compiler::Op rope_k_op = *candidate_rope[k_idx];
  const std::vector<LiteRtOp>& layout_k_ops = candidate_k_layout[k_idx];

  const auto parsed_rope_k = detail::ParseRope(rope_k_op, decline);
  if (!parsed_rope_k.has_value() || parsed_rope_k->heads != kv_heads ||
      parsed_rope_k->tokens != tokens || parsed_rope_k->depth != depth) {
    return detail::Decline(decline, "key odml.rope shape mismatch");
  }
  if ((started_at_q && rope_q_op->Get() != rope.Get()) ||
      (!started_at_q && rope_k_op.Get() != rope.Get())) {
    return detail::Decline(decline, "starting rope did not match canonical site");
  }

  // Value norm scale must be all 1.0f, followed by LAYOUT -> v.
  if (!parsed_norm_v.all_ones) {
    return detail::Decline(decline, "value norm scale is not all ones");
  }
  std::vector<LiteRtOp> layout_v_ops;
  const auto v_tensor = detail::WalkLayoutForwardToV(
      norm_v.Outputs()[0], tokens, kv_heads, depth, layout_v_ops, decline);
  if (!v_tensor.has_value()) return std::nullopt;

  // Condition 7: equal epsilon across all three norms.
  if (parsed_norm_q->epsilon != parsed_norm_k.epsilon ||
      parsed_norm_q->epsilon != parsed_norm_v.epsilon) {
    return detail::Decline(decline, "the three head norms have different epsilons");
  }

  // Condition 8: both ropes share the same positions tensor and RoPE attrs.
  if (rope_q_op->Inputs()[1].Get() != rope_k_op.Inputs()[1].Get()) {
    return detail::Decline(decline,
                           "query and key ropes read different positions tensors");
  }
  if (parsed_rope_q->min_timescale != parsed_rope_k->min_timescale ||
      parsed_rope_q->max_timescale != parsed_rope_k->max_timescale ||
      parsed_rope_q->proportion != parsed_rope_k->proportion) {
    return detail::Decline(decline,
                           "query and key ropes have different attributes");
  }

  SharedKvHeads site;
  site.qkv = qkv;
  site.positions = rope_q_op->Inputs()[1];
  site.q_scale = parsed_norm_q->scale;
  site.k_scale = parsed_norm_k.scale;
  site.q = rope_q_op->Outputs()[0];
  site.k = rope_k_op.Outputs()[0];
  site.v = *v_tensor;
  site.tokens = tokens;
  site.heads = heads;
  site.kv_heads = kv_heads;
  site.depth = depth;
  site.rotary = parsed_rope_q->rotary;
  site.epsilon = parsed_norm_q->epsilon;
  site.min_timescale = parsed_rope_q->min_timescale;
  site.max_timescale = parsed_rope_q->max_timescale;
  site.rope_q = rope_q_op->Get();
  site.rope_k = rope_k_op.Get();

  // Canonical member order (independent of whether we started at rope_q or rope_k).
  const auto add_member = [&](LiteRtOp member) { site.members.push_back(member); };
  add_member(slice_q.Get());
  add_member(reshape_q.Get());
  add_member(norm_q.Get());
  for (LiteRtOp op : layout_q_ops) add_member(op);
  add_member(rope_q_op->Get());
  add_member(slice_k.Get());
  add_member(reshape_k.Get());
  add_member(norm_k.Get());
  for (LiteRtOp op : layout_k_ops) add_member(op);
  add_member(rope_k_op.Get());
  add_member(norm_v.Get());
  for (LiteRtOp op : layout_v_ops) add_member(op);

  std::unordered_set<LiteRtOp> unique_members(site.members.begin(),
                                              site.members.end());
  if (unique_members.size() != site.members.size()) {
    return detail::Decline(decline, "matched site contains duplicate ops");
  }
  return site;
}

// Selected shared-KV odml.rope ops whose matched site cannot be lowered intact
// in its partition: either a member op is missing from `island_of` or lies in
// another island (e.g. dropped by DISABLE_OPS / ENABLE_OPS / MAX_SELECTED_OPS
// or split across islands), or an external reader of q, k, or v in the same
// island is ordered at or before the site's anchor (the earlier of rope_q and
// rope_k). Dropping these ropes lets LiteRT inline them cleanly instead of
// failing at build time.
inline std::vector<LiteRtOp> SplitSharedKvHeadRopes(
    const litert::compiler::Subgraph& graph,
    const std::unordered_map<LiteRtOp, size_t>& island_of) {
  const auto ops = graph.Ops();
  std::unordered_map<LiteRtOp, size_t> op_order;
  op_order.reserve(ops.size());
  for (size_t i = 0; i < ops.size(); ++i) {
    op_order[ops[i].Get()] = i;
  }
  std::unordered_set<LiteRtOp> dropped;
  std::vector<LiteRtOp> result;
  const auto mark_drop = [&](LiteRtOp rope_op) {
    if (rope_op != nullptr && island_of.count(rope_op) != 0 &&
        dropped.insert(rope_op).second) {
      result.push_back(rope_op);
    }
  };
  for (const auto& op : ops) {
    const auto island_it = island_of.find(op.Get());
    if (island_it == island_of.end() ||
        !shared_kv_heads_match_internal::IsCompositeNamed(op, "odml.rope")) {
      continue;
    }
    const auto site = MatchSharedKvHeads(op);
    if (!site.has_value()) {
      continue;
    }
    const size_t island = island_it->second;
    bool intact = true;
    for (LiteRtOp member : site->members) {
      const auto it = island_of.find(member);
      if (it == island_of.end() || it->second != island ||
          op_order.count(member) == 0) {
        intact = false;
        break;
      }
    }
    if (intact) {
      const size_t anchor_pos =
          std::min(op_order.at(site->rope_q), op_order.at(site->rope_k));
      const litert::compiler::Tensor outputs[3] = {site->q, site->k, site->v};
      for (const auto& out : outputs) {
        for (const auto& use : out.Uses()) {
          const LiteRtOp user = use.user.Get();
          const auto user_it = island_of.find(user);
          if (user_it != island_of.end() && user_it->second == island &&
              op_order.count(user) != 0 && op_order.at(user) <= anchor_pos) {
            intact = false;
            break;
          }
        }
        if (!intact) break;
      }
    }
    if (!intact) {
      mark_drop(site->rope_q);
      mark_drop(site->rope_k);
    }
  }
  return result;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_SHARED_KV_HEADS_MATCH_H_
