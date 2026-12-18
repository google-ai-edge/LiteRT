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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_INT8_SWIGLU_MATCH_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_INT8_SWIGLU_MATCH_H_

// Pure host matcher (no TensorRT/CUDA dependency) for the SiLU SwiGLU gate of a
// fused gate/up FULLY_CONNECTED projection y [.., 2N], lowered to a ranged-gate
// LiteRtNvidiaSubbyteGemv plugin. Accepts both exporter spellings:
//   (a) out = odml.swiglu(y)   (gate_size == N, activation absent or "silu")
//   (b) g = slice(y)[.., :N]; u = slice(y)[.., N:]
//       out = MUL(MUL(g, LOGISTIC(g)), u)
//
// Non-silent decline strings returned via `*decline` (silent declines leave
// `*decline` null when `fc` does not look like a gate/up projection at all):
//   - "swiglu composite shape or arity is invalid"
//   - "swiglu composite gate_size does not match projection"
//   - "swiglu composite activation is not silu"
//   - "projection output has extra readers"
//   - "swiglu slice is not a contiguous last-axis slice"
//   - "swiglu slices are not [0, N) and [N, 2N)"
//   - "intermediate result is a subgraph output"
//   - "gate slice has extra readers"
//   - "gate slice is not fed to silu"
//   - "silu logistic has multiple readers"
//   - "silu mul has fused activation"
//   - "silu output has multiple readers"
//   - "up slice has multiple readers"
//   - "gated product mul is invalid"
//   - "gated product mul has fused activation"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_tfl_types.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/compiler/cc/litert_op_options.h"
#include "litert/vendors/nvidia/compiler/hc_inject_norm_match.h"

namespace litert::nvidia {

namespace int8_swiglu_match_internal {

struct LastAxisSlice {
  litert::compiler::Tensor source;
  int32_t begin = 0;
  int32_t count = 0;
};

inline bool HasNoFusedActivationExt(const litert::compiler::Op& op) {
  if (op.Code() == kLiteRtOpCodeTflAdd || op.Code() == kLiteRtOpCodeTflMul) {
    return hc_inject_norm_match_internal::HasNoFusedActivation(op);
  }
  const LiteRtCompilerContext* ctx = op.ctx();
  if (ctx == nullptr) return false;
  uint32_t act = litert::kActivationFunctionTypeNone;
  if (op.Code() == kLiteRtOpCodeTflFullyConnected) {
    return LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                              get_fully_connected_fused_activation_option) &&
           ctx->get_fully_connected_fused_activation_option(op.Get(), &act) ==
               kLiteRtStatusOk &&
           act == litert::kActivationFunctionTypeNone;
  }
  return false;
}

inline std::optional<LastAxisSlice> ParseLastAxisSlice(
    const litert::compiler::Op& op) {
  if (op.Inputs().empty() || op.Outputs().size() != 1) {
    return std::nullopt;
  }
  const litert::compiler::Tensor src = op.Inputs()[0];
  const litert::compiler::Tensor out = op.Outputs()[0];
  if (src.HasWeights() ||
      !hc_inject_norm_match_internal::IsUnquantizedFloat(src) ||
      !hc_inject_norm_match_internal::IsUnquantizedFloat(out)) {
    return std::nullopt;
  }
  const auto src_dims = hc_inject_norm_match_internal::PositiveStaticDims(src);
  const auto out_dims = hc_inject_norm_match_internal::PositiveStaticDims(out);
  if (!src_dims || !out_dims || src_dims->empty() || src_dims->size() > 8 ||
      out_dims->size() != src_dims->size()) {
    return std::nullopt;
  }
  const size_t rank = src_dims->size();
  for (size_t a = 0; a + 1 < rank; ++a) {
    if ((*out_dims)[a] != (*src_dims)[a]) {
      return std::nullopt;
    }
  }
  const int32_t stride = src_dims->back();

  if (op.Code() == kLiteRtOpCodeTflSlice && op.Inputs().size() == 3) {
    const auto begin =
        hc_inject_norm_match_internal::ReadIntVector(op.Inputs()[1]);
    const auto size =
        hc_inject_norm_match_internal::ReadIntVector(op.Inputs()[2]);
    if (!begin || !size || begin->size() != rank || size->size() != rank) {
      return std::nullopt;
    }
    for (size_t a = 0; a + 1 < rank; ++a) {
      if ((*begin)[a] != 0 ||
          ((*size)[a] != -1 && (*size)[a] != (*src_dims)[a])) {
        return std::nullopt;
      }
    }
    const int32_t off = begin->back();
    if (off < 0 || off >= stride) {
      return std::nullopt;
    }
    const int32_t len = size->back() == -1 ? stride - off : size->back();
    if (len <= 0 || static_cast<int64_t>(off) + len > stride ||
        out_dims->back() != len) {
      return std::nullopt;
    }
    return LastAxisSlice{src, off, len};
  }

  if (op.Code() == kLiteRtOpCodeTflStridedSlice && op.Inputs().size() == 4) {
    const LiteRtCompilerContext* ctx = op.ctx();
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
      return std::nullopt;
    }
    int32_t begin_mask = 0;
    int32_t end_mask = 0;
    int32_t shrink_mask = 0;
    int32_t ellipsis_mask = 0;
    int32_t new_axis_mask = 0;
    bool offset_flag = false;
    if (ctx->get_strided_slice_begin_mask_option(op.Get(), &begin_mask) !=
            kLiteRtStatusOk ||
        ctx->get_strided_slice_end_mask_option(op.Get(), &end_mask) !=
            kLiteRtStatusOk ||
        ctx->get_strided_slice_shrink_axis_mask_option(
            op.Get(), &shrink_mask) != kLiteRtStatusOk ||
        ctx->get_strided_slice_ellipsis_mask_option(op.Get(), &ellipsis_mask) !=
            kLiteRtStatusOk ||
        ctx->get_strided_slice_new_axis_mask_option(op.Get(), &new_axis_mask) !=
            kLiteRtStatusOk ||
        ctx->get_strided_slice_offset_option(op.Get(), &offset_flag) !=
            kLiteRtStatusOk) {
      return std::nullopt;
    }
    if (shrink_mask != 0 || ellipsis_mask != 0 || new_axis_mask != 0 ||
        offset_flag) {
      return std::nullopt;
    }
    const auto begin =
        hc_inject_norm_match_internal::ReadIntVector(op.Inputs()[1]);
    const auto end =
        hc_inject_norm_match_internal::ReadIntVector(op.Inputs()[2]);
    const auto strides =
        hc_inject_norm_match_internal::ReadIntVector(op.Inputs()[3]);
    if (!begin || !end || !strides || begin->size() != rank ||
        end->size() != rank || strides->size() != rank) {
      return std::nullopt;
    }
    for (size_t a = 0; a < rank; ++a) {
      if ((*strides)[a] != 1) {
        return std::nullopt;
      }
      const int64_t dim = (*src_dims)[a];
      int64_t b = 0;
      if ((begin_mask & (1 << a)) == 0) {
        const int64_t raw = (*begin)[a];
        b = std::clamp<int64_t>(raw < 0 ? raw + dim : raw, 0, dim);
      }
      int64_t e = dim;
      if ((end_mask & (1 << a)) == 0) {
        const int64_t raw = (*end)[a];
        e = std::clamp<int64_t>(raw < 0 ? raw + dim : raw, 0, dim);
      }
      if (a + 1 < rank) {
        if (b != 0 || e != dim) {
          return std::nullopt;
        }
      } else {
        if (b < 0 || e > dim || e <= b || out_dims->back() != e - b) {
          return std::nullopt;
        }
        return LastAxisSlice{src, static_cast<int32_t>(b),
                             static_cast<int32_t>(e - b)};
      }
    }
  }
  return std::nullopt;
}

}  // namespace int8_swiglu_match_internal

// The SiLU gate of a fused gate/up projection: silu(y[.., :N]) * y[.., N:] of a
// FULLY_CONNECTED's result y [.., 2N], as an odml.swiglu composite or as its
// ops.
struct SiluSwigluSite {
  int32_t gate_size = 0;
  // The product; any number of readers.
  std::optional<litert::compiler::Tensor> output;
  // Every op after the FULLY_CONNECTED up to the product.
  std::vector<LiteRtOp> members;
};

// nullopt when `fc`'s result is not gated so. *decline (when given) is then a
// static string naming the condition that failed, or null when `fc` does not
// look like a gate/up projection at all.
inline std::optional<SiluSwigluSite> MatchSiluSwiglu(
    const litert::compiler::Op& fc,
    const std::unordered_set<LiteRtTensor>& graph_outputs,
    const char** decline = nullptr) {
  if (decline != nullptr) {
    *decline = nullptr;
  }
  const auto fail = [&](const char* reason) -> std::optional<SiluSwigluSite> {
    if (decline != nullptr) {
      *decline = reason;
    }
    return std::nullopt;
  };

  // Preconditions on `fc` (silent decline on failure).
  if (fc.ctx() == nullptr || fc.Get() == nullptr ||
      fc.Code() != kLiteRtOpCodeTflFullyConnected || fc.Inputs().size() != 2 ||
      fc.Outputs().size() != 1 ||
      !int8_swiglu_match_internal::HasNoFusedActivationExt(fc)) {
    return std::nullopt;
  }
  const LiteRtCompilerContext* ctx = fc.ctx();
  if (LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                         get_fully_connected_weights_format_option)) {
    uint32_t weights_format =
        litert::kFullyConnectedOptionsWeightsFormatDefault;
    if (ctx->get_fully_connected_weights_format_option(
            fc.Get(), &weights_format) != kLiteRtStatusOk ||
        weights_format != litert::kFullyConnectedOptionsWeightsFormatDefault) {
      return std::nullopt;
    }
  }
  const litert::compiler::Tensor weights = fc.Inputs()[1];
  const auto w_dims =
      hc_inject_norm_match_internal::PositiveStaticDims(weights);
  if (!weights.HasWeights() || weights.GetDefiningOp().HasValue() || !w_dims ||
      w_dims->size() != 2 || (*w_dims)[0] <= 0 || (*w_dims)[0] % 2 != 0 ||
      (*w_dims)[1] <= 0) {
    return std::nullopt;
  }
  const int32_t two_n = (*w_dims)[0];
  const int32_t n = two_n / 2;
  const int32_t k = (*w_dims)[1];

  const litert::compiler::Tensor x = fc.Inputs()[0];
  const litert::compiler::Tensor y = fc.Outputs()[0];
  if (x.HasWeights() || y.HasWeights() ||
      !hc_inject_norm_match_internal::IsUnquantizedFloat(x) ||
      !hc_inject_norm_match_internal::IsUnquantizedFloat(y) ||
      graph_outputs.count(y.Get()) != 0) {
    return std::nullopt;
  }
  const auto y_dims = hc_inject_norm_match_internal::PositiveStaticDims(y);
  const auto y_el = hc_inject_norm_match_internal::TotalElements(y);
  const auto x_el = hc_inject_norm_match_internal::TotalElements(x);
  if (!y_dims || y_dims->empty() || y_dims->back() != two_n ||
      !y_el.has_value() || !x_el.has_value() || *y_el % two_n != 0) {
    return std::nullopt;
  }
  const int64_t rows = *y_el / two_n;
  if (*x_el != rows * static_cast<int64_t>(k)) {
    return std::nullopt;
  }
  const int64_t half_el = rows * static_cast<int64_t>(n);

  const auto y_uses = y.Uses();
  if (y_uses.empty()) {
    return std::nullopt;
  }

  // Spelling (a): single reader is an odml.swiglu composite.
  bool any_swiglu_comp = false;
  for (const auto& use : y_uses) {
    const auto name = hc_inject_norm_match_internal::CompositeName(use.user);
    if (name.has_value() && std::strcmp(*name, "odml.swiglu") == 0) {
      any_swiglu_comp = true;
      break;
    }
  }
  if (any_swiglu_comp) {
    if (y_uses.size() != 1 || y_uses[0].user_arg_ind != 0) {
      return fail("projection output has extra readers");
    }
    const litert::compiler::Op comp = y_uses[0].user;
    if (comp.Inputs().size() != 1 || comp.Outputs().size() != 1) {
      return fail("swiglu composite shape or arity is invalid");
    }
    const litert::compiler::Tensor out = comp.Outputs()[0];
    const auto out_dims =
        hc_inject_norm_match_internal::PositiveStaticDims(out);
    const auto out_el = hc_inject_norm_match_internal::TotalElements(out);
    bool dims_ok = out_dims.has_value() && out_dims->size() == y_dims->size() &&
                   out_dims->back() == n && out_el.has_value() &&
                   *out_el == half_el;
    for (size_t a = 0; dims_ok && a + 1 < y_dims->size(); ++a) {
      dims_ok = (*out_dims)[a] == (*y_dims)[a];
    }
    if (out.HasWeights() ||
        !hc_inject_norm_match_internal::IsUnquantizedFloat(out) || !dims_ok) {
      return fail("swiglu composite shape or arity is invalid");
    }
    litert::compiler::CompositeOptions options;
    if (options.InitFromOp(comp.ctx(), comp.Get()) != kLiteRtStatusOk ||
        !options.attributes_map.has_value()) {
      return fail("swiglu composite gate_size does not match projection");
    }
    const auto gate_size_attr = options.attributes_map.value()["gate_size"];
    if (gate_size_attr.IsNull() || !gate_size_attr.IsInt() ||
        gate_size_attr.AsInt64() != n) {
      return fail("swiglu composite gate_size does not match projection");
    }
    const auto act_attr = options.attributes_map.value()["activation"];
    if (!act_attr.IsNull()) {
      if (!act_attr.IsString() || act_attr.AsString().str() != "silu") {
        return fail("swiglu composite activation is not silu");
      }
    }
    SiluSwigluSite site;
    site.gate_size = n;
    site.output = out;
    site.members = {comp.Get()};
    return site;
  }

  // Spelling (b): y is read by two last-axis slices [0, N) and [N, 2N),
  // followed by MUL(MUL(g, LOGISTIC(g)), u). Only emit a decline reason if at
  // least one reader of y is a slice.
  bool any_slice = false;
  for (const auto& use : y_uses) {
    const LiteRtOpCode code = use.user.Code();
    if (code == kLiteRtOpCodeTflSlice ||
        code == kLiteRtOpCodeTflStridedSlice) {
      any_slice = true;
      break;
    }
  }
  if (!any_slice) {
    return std::nullopt;
  }
  if (y_uses.size() != 2 || y_uses[0].user.Get() == y_uses[1].user.Get()) {
    return fail("projection output has extra readers");
  }

  std::optional<litert::compiler::Op> g_slice_op;
  std::optional<litert::compiler::Op> u_slice_op;
  for (const auto& use : y_uses) {
    const auto parsed = int8_swiglu_match_internal::ParseLastAxisSlice(use.user);
    if (!parsed.has_value() || parsed->source.Get() != y.Get()) {
      return fail("swiglu slice is not a contiguous last-axis slice");
    }
    if (parsed->begin == 0 && parsed->count == n && !g_slice_op.has_value()) {
      g_slice_op = use.user;
    } else if (parsed->begin == n && parsed->count == n &&
               !u_slice_op.has_value()) {
      u_slice_op = use.user;
    } else {
      return fail("swiglu slices are not [0, N) and [N, 2N)");
    }
  }
  if (!g_slice_op.has_value() || !u_slice_op.has_value()) {
    return fail("swiglu slices are not [0, N) and [N, 2N)");
  }

  const litert::compiler::Tensor g = g_slice_op->Outputs()[0];
  const litert::compiler::Tensor u = u_slice_op->Outputs()[0];
  if (graph_outputs.count(g.Get()) != 0 || graph_outputs.count(u.Get()) != 0) {
    return fail("intermediate result is a subgraph output");
  }

  const auto g_uses = g.Uses();
  if (g_uses.size() != 2) {
    return fail("gate slice has extra readers");
  }
  std::optional<litert::compiler::Op> logistic_op;
  std::optional<litert::compiler::Op> silu_mul_op;
  for (const auto& use : g_uses) {
    if (use.user.Code() == kLiteRtOpCodeTflLogistic &&
        !logistic_op.has_value()) {
      logistic_op = use.user;
    } else if (use.user.Code() == kLiteRtOpCodeTflMul &&
               !silu_mul_op.has_value()) {
      silu_mul_op = use.user;
    }
  }
  if (!logistic_op.has_value() || !silu_mul_op.has_value() ||
      logistic_op->Inputs().size() != 1 || logistic_op->Outputs().size() != 1 ||
      silu_mul_op->Inputs().size() != 2 || silu_mul_op->Outputs().size() != 1) {
    return fail("gate slice is not fed to silu");
  }
  const litert::compiler::Tensor sig_g = logistic_op->Outputs()[0];
  const auto g_dims = hc_inject_norm_match_internal::PositiveStaticDims(g);
  const auto sig_dims =
      hc_inject_norm_match_internal::PositiveStaticDims(sig_g);
  if (sig_g.HasWeights() ||
      !hc_inject_norm_match_internal::IsUnquantizedFloat(sig_g) || !g_dims ||
      !sig_dims || *sig_dims != *g_dims) {
    return fail("gate slice is not fed to silu");
  }
  if (graph_outputs.count(sig_g.Get()) != 0) {
    return fail("intermediate result is a subgraph output");
  }
  if (sig_g.Uses().size() != 1) {
    return fail("silu logistic has multiple readers");
  }
  const bool mul1_operands_ok =
      (silu_mul_op->Inputs()[0].Get() == g.Get() &&
       silu_mul_op->Inputs()[1].Get() == sig_g.Get()) ||
      (silu_mul_op->Inputs()[0].Get() == sig_g.Get() &&
       silu_mul_op->Inputs()[1].Get() == g.Get());
  if (!mul1_operands_ok) {
    return fail("gate slice is not fed to silu");
  }
  if (!int8_swiglu_match_internal::HasNoFusedActivationExt(*silu_mul_op)) {
    return fail("silu mul has fused activation");
  }
  const litert::compiler::Tensor silu_g = silu_mul_op->Outputs()[0];
  const auto silu_dims =
      hc_inject_norm_match_internal::PositiveStaticDims(silu_g);
  const auto silu_el = hc_inject_norm_match_internal::TotalElements(silu_g);
  if (silu_g.HasWeights() ||
      !hc_inject_norm_match_internal::IsUnquantizedFloat(silu_g) ||
      !silu_dims || *silu_dims != *g_dims || !silu_el.has_value() ||
      *silu_el != half_el) {
    return fail("gate slice is not fed to silu");
  }
  if (graph_outputs.count(silu_g.Get()) != 0) {
    return fail("intermediate result is a subgraph output");
  }
  const auto silu_uses = silu_g.Uses();
  if (silu_uses.size() != 1) {
    return fail("silu output has multiple readers");
  }
  const auto u_uses = u.Uses();
  if (u_uses.size() != 1) {
    return fail("up slice has multiple readers");
  }
  const litert::compiler::Op prod_mul = silu_uses[0].user;
  if (prod_mul.Get() != u_uses[0].user.Get() ||
      prod_mul.Code() != kLiteRtOpCodeTflMul ||
      prod_mul.Inputs().size() != 2 || prod_mul.Outputs().size() != 1) {
    return fail("gated product mul is invalid");
  }
  const bool mul2_operands_ok =
      (prod_mul.Inputs()[0].Get() == silu_g.Get() &&
       prod_mul.Inputs()[1].Get() == u.Get()) ||
      (prod_mul.Inputs()[0].Get() == u.Get() &&
       prod_mul.Inputs()[1].Get() == silu_g.Get());
  if (!mul2_operands_ok) {
    return fail("gated product mul is invalid");
  }
  if (!int8_swiglu_match_internal::HasNoFusedActivationExt(prod_mul)) {
    return fail("gated product mul has fused activation");
  }
  const litert::compiler::Tensor out = prod_mul.Outputs()[0];
  const auto out_dims = hc_inject_norm_match_internal::PositiveStaticDims(out);
  const auto out_el = hc_inject_norm_match_internal::TotalElements(out);
  const auto u_dims = hc_inject_norm_match_internal::PositiveStaticDims(u);
  if (out.HasWeights() ||
      !hc_inject_norm_match_internal::IsUnquantizedFloat(out) || !out_dims ||
      !u_dims || out_dims->empty() || out_dims->back() != n ||
      !out_el.has_value() || *out_el != half_el ||
      !hc_inject_norm_match_internal::CheckBroadcast(*silu_dims, *u_dims,
                                                     *out_dims)) {
    return fail("gated product mul is invalid");
  }

  SiluSwigluSite site;
  site.gate_size = n;
  site.output = out;
  site.members = {g_slice_op->Get(), u_slice_op->Get(), logistic_op->Get(),
                  silu_mul_op->Get(), prod_mul.Get()};
  return site;
}

// Where the members of a GEMV group are in the two outputs of a plugin with a
// ranged gate.
struct Int8SwigluGroupLayout {
  int32_t gate_first = 0;  // the gated member's first weight row
  int32_t gate_size = 0;   // half its rows
  int32_t plain_rows = 0;  // the width of output 1 (0: no output 1)
  // A plain member's first column in output 1; -1 for the gated member.
  std::vector<int32_t> plain_offset;
};

inline Int8SwigluGroupLayout LayoutInt8SwigluGroup(
    const std::vector<int32_t>& row_counts, size_t gated_member) {
  Int8SwigluGroupLayout layout;
  layout.plain_offset.assign(row_counts.size(), -1);
  int32_t row_cursor = 0;
  int32_t plain_cursor = 0;
  for (size_t i = 0; i < row_counts.size(); ++i) {
    if (i == gated_member) {
      layout.gate_first = row_cursor;
      layout.gate_size = row_counts[i] / 2;
    } else {
      layout.plain_offset[i] = plain_cursor;
      plain_cursor += row_counts[i];
    }
    row_cursor += row_counts[i];
  }
  layout.plain_rows = plain_cursor;
  return layout;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_INT8_SWIGLU_MATCH_H_
