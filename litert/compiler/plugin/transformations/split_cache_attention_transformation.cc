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

#include "litert/compiler/plugin/transformations/split_cache_attention_transformation.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"

namespace {

using litert::Expected;
using litert::Unexpected;

// Maximum cache sequence length for multi-KV-head (`BK > 1`) decode where the
// transposed form is chosen in adaptive mode. Measured on Qualcomm Hexagon HTP:
// above this length, standard `adj_y = true` attention streams contiguous
// `H`-sized cache rows faster than the transposed form.
constexpr int32_t kMaxMultiHeadCacheLenForTransposedDecode = 2048;

// Which (T, S, BK) shapes are rewritten to the transposed form.
enum class RewriteScope {
  // Decode (`T == 1`) with `S <= 2048` or a single KV head.
  kAdaptive,
  // Every matched shape.
  kAll,
};

bool ShouldRewriteToTransposed(RewriteScope scope, int32_t bk, int32_t t,
                               int32_t s) {
  if (scope == RewriteScope::kAll) {
    return true;
  }
  return t == 1 && (s <= kMaxMultiHeadCacheLenForTransposedDecode || bk == 1);
}

using Dims4Array = std::array<int32_t, 4>;
constexpr Dims4Array kSwapLastTwoPerm = {0, 1, 3, 2};

bool HasArity(const LiteRtCompilerContext* ctx, LiteRtOp op,
              LiteRtParamIndex expected_inputs,
              LiteRtParamIndex expected_outputs) {
  LiteRtParamIndex num_inputs = 0;
  LiteRtParamIndex num_outputs = 0;
  return ctx->get_num_op_inputs(op, &num_inputs) == kLiteRtStatusOk &&
         ctx->get_num_op_outputs(op, &num_outputs) == kLiteRtStatusOk &&
         num_inputs == expected_inputs && num_outputs == expected_outputs;
}

LiteRtTensor OpInput(const LiteRtCompilerContext* ctx, LiteRtOp op,
                     LiteRtParamIndex index) {
  LiteRtTensor tensor = nullptr;
  if (ctx->get_op_input(op, index, &tensor) != kLiteRtStatusOk) {
    return nullptr;
  }
  return tensor;
}

LiteRtTensor OpOutput(const LiteRtCompilerContext* ctx, LiteRtOp op,
                      LiteRtParamIndex index) {
  LiteRtTensor tensor = nullptr;
  if (ctx->get_op_output(op, index, &tensor) != kLiteRtStatusOk) {
    return nullptr;
  }
  return tensor;
}

std::optional<LiteRtRankedTensorType> GetRankedType(
    const LiteRtCompilerContext* ctx, LiteRtTensor tensor) {
  if (tensor == nullptr) {
    return std::nullopt;
  }
  LiteRtTensorTypeId type_id = kLiteRtUnrankedTensorType;
  if (ctx->get_tensor_type_id(tensor, &type_id) != kLiteRtStatusOk ||
      type_id != kLiteRtRankedTensorType) {
    return std::nullopt;
  }
  LiteRtRankedTensorType ranked{};
  if (ctx->get_ranked_tensor_type(tensor, &ranked) != kLiteRtStatusOk) {
    return std::nullopt;
  }
  return ranked;
}

std::optional<Dims4Array> Dims4(const LiteRtCompilerContext* ctx,
                                LiteRtTensor tensor) {
  auto ranked = GetRankedType(ctx, tensor);
  if (!ranked || ranked->layout.rank != 4) {
    return std::nullopt;
  }
  return Dims4Array{ranked->layout.dimensions[0], ranked->layout.dimensions[1],
                    ranked->layout.dimensions[2], ranked->layout.dimensions[3]};
}

std::optional<LiteRtQuantizationTypeId> GetQuantType(
    const LiteRtCompilerContext* ctx, LiteRtTensor tensor) {
  LiteRtQuantizationTypeId q_type = kLiteRtQuantizationNone;
  if (ctx->get_quantization_type_id(tensor, &q_type) != kLiteRtStatusOk) {
    return std::nullopt;
  }
  return q_type;
}

bool IsFloat32(const LiteRtCompilerContext* ctx, LiteRtTensor tensor) {
  auto ranked = GetRankedType(ctx, tensor);
  auto q_type = GetQuantType(ctx, tensor);
  return ranked && q_type &&
         ranked->element_type == kLiteRtElementTypeFloat32 &&
         *q_type == kLiteRtQuantizationNone;
}

bool IsQuantizedInt(const LiteRtCompilerContext* ctx, LiteRtTensor tensor) {
  auto ranked = GetRankedType(ctx, tensor);
  auto q_type = GetQuantType(ctx, tensor);
  return ranked && q_type &&
         (ranked->element_type == kLiteRtElementTypeInt16 ||
          ranked->element_type == kLiteRtElementTypeInt8) &&
         *q_type == kLiteRtQuantizationPerTensor;
}

// Rejects unsupported types and float/quantized mixes (swapping Float32 x Int8
// into Int8 x Float32 triggers UB in TFLite BatchMatMul and is invalid on NPU).
// Homogeneous Float32 and per-tensor quantized Int8/Int16 combinations
// (including A16W8 Int16 x Int8 -> Int16 attention) are allowed.
bool AreSupportedBmmTypes(const LiteRtCompilerContext* ctx, LiteRtTensor lhs,
                          LiteRtTensor rhs, LiteRtTensor out) {
  if (IsFloat32(ctx, lhs) && IsFloat32(ctx, rhs) && IsFloat32(ctx, out)) {
    return true;
  }
  return IsQuantizedInt(ctx, lhs) && IsQuantizedInt(ctx, rhs) &&
         IsQuantizedInt(ctx, out);
}

bool MatchesDomain(const LiteRtCompilerContext* ctx, LiteRtTensor tensor,
                   bool is_float) {
  return is_float ? IsFloat32(ctx, tensor) : IsQuantizedInt(ctx, tensor);
}

bool SameQuantParams(const LiteRtCompilerContext* ctx, LiteRtTensor a,
                     LiteRtTensor b) {
  auto a_ranked = GetRankedType(ctx, a);
  auto b_ranked = GetRankedType(ctx, b);
  auto a_q = GetQuantType(ctx, a);
  auto b_q = GetQuantType(ctx, b);
  if (!a_ranked || !b_ranked || !a_q || !b_q ||
      a_ranked->element_type != b_ranked->element_type || *a_q != *b_q) {
    return false;
  }
  if (*a_q == kLiteRtQuantizationPerTensor) {
    LiteRtQuantizationPerTensor qa{};
    LiteRtQuantizationPerTensor qb{};
    if (ctx->get_per_tensor_quantization(a, &qa) != kLiteRtStatusOk ||
        ctx->get_per_tensor_quantization(b, &qb) != kLiteRtStatusOk) {
      return false;
    }
    return qa.scale == qb.scale && qa.zero_point == qb.zero_point;
  }
  return true;
}

bool IsSubgraphOutput(const LiteRtCompilerContext* ctx, LiteRtTensor tensor) {
  if (tensor == nullptr) {
    return false;
  }
  if (!LITERT_ABI_HAS_API(ctx, /*req_major=*/1, get_tensor_subgraph)) {
    return true;
  }
  LiteRtSubgraph subgraph = nullptr;
  if (ctx->get_tensor_subgraph(tensor, &subgraph) != kLiteRtStatusOk) {
    return true;
  }
  if (subgraph == nullptr) {
    return false;
  }
  LiteRtParamIndex num_outputs = 0;
  if (ctx->get_num_subgraph_outputs(subgraph, &num_outputs) !=
      kLiteRtStatusOk) {
    return true;
  }
  for (LiteRtParamIndex i = 0; i < num_outputs; ++i) {
    LiteRtTensor output = nullptr;
    if (ctx->get_subgraph_output(subgraph, i, &output) != kLiteRtStatusOk) {
      return true;
    }
    if (output == tensor) {
      return true;
    }
  }
  return false;
}

bool HasSingleUse(const LiteRtCompilerContext* ctx, LiteRtTensor tensor) {
  LiteRtParamIndex num_uses = 0;
  return ctx->get_num_tensor_uses(tensor, &num_uses) == kLiteRtStatusOk &&
         num_uses == 1;
}

LiteRtOp GetDefiningOp(const LiteRtCompilerContext* ctx, LiteRtTensor tensor) {
  bool has_def = false;
  LiteRtTensorDefiningOp def{};
  if (ctx->get_tensor_defining_op(tensor, &has_def, &def) != kLiteRtStatusOk ||
      !has_def) {
    return nullptr;
  }
  return def.op;
}

std::optional<Dims4Array> ReadConstInt32Vec4(const LiteRtCompilerContext* ctx,
                                             LiteRtTensor tensor) {
  auto ranked = GetRankedType(ctx, tensor);
  auto q_type = GetQuantType(ctx, tensor);
  if (!ranked || !q_type || ranked->element_type != kLiteRtElementTypeInt32 ||
      *q_type != kLiteRtQuantizationNone || ranked->layout.rank != 1 ||
      ranked->layout.dimensions[0] != 4) {
    return std::nullopt;
  }
  LiteRtWeights weights = nullptr;
  const void* addr = nullptr;
  size_t size = 0;
  if (ctx->get_tensor_weights(tensor, &weights) != kLiteRtStatusOk ||
      weights == nullptr ||
      ctx->get_weights_bytes(weights, &addr, &size) != kLiteRtStatusOk ||
      addr == nullptr || size != 4 * sizeof(int32_t)) {
    return std::nullopt;
  }
  Dims4Array values{};
  std::memcpy(values.data(), addr, sizeof(values));
  return values;
}

LiteRtLayout MakeLayout(absl::Span<const int32_t> dims) {
  LiteRtLayout layout{};
  layout.rank = static_cast<uint32_t>(dims.size());
  layout.has_strides = false;
  for (size_t i = 0; i < dims.size(); ++i) {
    layout.dimensions[i] = dims[i];
  }
  return layout;
}

std::string MakeNamespacedTensorName(const LiteRtCompilerContext* ctx,
                                     LiteRtTensor like, absl::string_view tag) {
  const char* raw_name = nullptr;
  if (ctx->get_tensor_name(like, &raw_name) != kLiteRtStatusOk ||
      raw_name == nullptr) {
    return std::string(tag);
  }
  absl::string_view name(raw_name);
  size_t semi = name.find(';');
  if (semi != absl::string_view::npos) {
    name = name.substr(0, semi);
  }
  size_t slash = name.rfind('/');
  if (slash == absl::string_view::npos) {
    return std::string(tag);
  }
  return absl::StrCat(name.substr(0, slash), "/", tag);
}

Expected<LiteRtTensor> ConstI32(const LiteRtCompilerContext* ctx,
                                LiteRtBuilder builder,
                                absl::Span<const int32_t> data) {
  if (!LITERT_ABI_HAS_API(ctx, /*req_major=*/1, build_tensor) ||
      !LITERT_ABI_HAS_API(ctx, /*req_major=*/1, build_weights)) {
    return Unexpected(kLiteRtStatusErrorWrongVersion);
  }
  const int32_t length = static_cast<int32_t>(data.size());
  LiteRtRankedTensorType ranked{kLiteRtElementTypeInt32, MakeLayout({length})};
  LiteRtTensor tensor = nullptr;
  LITERT_RETURN_IF_ERROR(ctx->build_tensor(
      builder, kLiteRtRankedTensorType, ranked, LiteRtUnrankedTensorType{},
      /*weights=*/nullptr, kLiteRtQuantizationNone,
      LiteRtQuantizationPerTensor{}, LiteRtQuantizationPerChannel{},
      LiteRtQuantizationBlockWise{}, /*name=*/nullptr, &tensor));
  LiteRtWeights weights = nullptr;
  LITERT_RETURN_IF_ERROR(ctx->build_weights(
      builder, reinterpret_cast<const uint8_t*>(data.data()),
      data.size() * sizeof(int32_t), tensor, &weights));
  return tensor;
}

Expected<LiteRtTensor> NewLike(const LiteRtCompilerContext* ctx,
                               LiteRtBuilder builder, LiteRtTensor like,
                               absl::Span<const int32_t> dims,
                               absl::string_view tag) {
  if (!LITERT_ABI_HAS_API(ctx, /*req_major=*/1, build_tensor)) {
    return Unexpected(kLiteRtStatusErrorWrongVersion);
  }
  auto like_ranked = GetRankedType(ctx, like);
  auto like_q = GetQuantType(ctx, like);
  if (!like_ranked || !like_q || dims.size() > LITERT_TENSOR_MAX_RANK) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument);
  }
  LiteRtRankedTensorType out_type{like_ranked->element_type, MakeLayout(dims)};
  LiteRtQuantizationTypeId q_type = kLiteRtQuantizationNone;
  LiteRtQuantizationPerTensor per_tensor_q{};
  if (*like_q == kLiteRtQuantizationPerTensor) {
    LITERT_RETURN_IF_ERROR(
        ctx->get_per_tensor_quantization(like, &per_tensor_q));
    q_type = kLiteRtQuantizationPerTensor;
  }
  std::string name;
  const char* name_ptr = nullptr;
  if (!tag.empty()) {
    name = MakeNamespacedTensorName(ctx, like, tag);
    name_ptr = name.c_str();
  }
  LiteRtTensor out = nullptr;
  LITERT_RETURN_IF_ERROR(ctx->build_tensor(
      builder, kLiteRtRankedTensorType, out_type, LiteRtUnrankedTensorType{},
      /*weights=*/nullptr, q_type, per_tensor_q, LiteRtQuantizationPerChannel{},
      LiteRtQuantizationBlockWise{}, name_ptr, &out));
  return out;
}

Expected<LiteRtOp> BuildOp(const LiteRtCompilerContext* ctx,
                           LiteRtBuilder builder, LiteRtOpCode code,
                           std::initializer_list<LiteRtTensor> inputs,
                           std::initializer_list<LiteRtTensor> outputs) {
  if (!LITERT_ABI_HAS_API(ctx, /*req_major=*/1, build_op)) {
    return Unexpected(kLiteRtStatusErrorWrongVersion);
  }
  std::vector<LiteRtTensor> in_vec(inputs);
  std::vector<LiteRtTensor> out_vec(outputs);
  LiteRtOp op = nullptr;
  LITERT_RETURN_IF_ERROR(ctx->build_op(builder, code, in_vec.size(),
                                       in_vec.data(), out_vec.size(),
                                       out_vec.data(), &op));
  return op;
}

LiteRtStatus EraseOp(const LiteRtCompilerContext* ctx, LiteRtBuilder builder,
                     LiteRtOp op) {
  if (!LITERT_ABI_HAS_API(ctx, /*req_major=*/1, erase_op)) {
    return kLiteRtStatusErrorWrongVersion;
  }
  return ctx->erase_op(builder, op);
}

Expected<void> BuildTransposeInto(const LiteRtCompilerContext* ctx,
                                  LiteRtBuilder builder, LiteRtTensor in,
                                  const Dims4Array& perm, LiteRtTensor out) {
  LITERT_ASSIGN_OR_RETURN(auto perm_t, ConstI32(ctx, builder, perm));
  LITERT_RETURN_IF_ERROR(
      BuildOp(ctx, builder, kLiteRtOpCodeTflTranspose, {in, perm_t}, {out}));
  return {};
}

Expected<LiteRtTensor> BuildTranspose(const LiteRtCompilerContext* ctx,
                                      LiteRtBuilder builder, LiteRtTensor in,
                                      LiteRtTensor like, const Dims4Array& perm,
                                      const Dims4Array& out_dims,
                                      absl::string_view tag) {
  LITERT_ASSIGN_OR_RETURN(auto out, NewLike(ctx, builder, like, out_dims, tag));
  LITERT_RETURN_IF_ERROR(BuildTransposeInto(ctx, builder, in, perm, out));
  return out;
}

Expected<LiteRtTensor> BuildBatchMatmul(const LiteRtCompilerContext* ctx,
                                        LiteRtBuilder builder, LiteRtTensor lhs,
                                        LiteRtTensor rhs, LiteRtTensor like,
                                        const Dims4Array& out_dims,
                                        bool asymmetric_quantize_input,
                                        bool adj_y, absl::string_view tag) {
  if (!LITERT_ABI_HAS_API(ctx, /*req_major=*/1, build_batch_matmul_op_option)) {
    return Unexpected(kLiteRtStatusErrorWrongVersion);
  }
  LITERT_ASSIGN_OR_RETURN(auto out, NewLike(ctx, builder, like, out_dims, tag));
  LITERT_ASSIGN_OR_RETURN(
      auto op,
      BuildOp(ctx, builder, kLiteRtOpCodeTflBatchMatmul, {lhs, rhs}, {out}));
  bool adj_x = false;
  LITERT_RETURN_IF_ERROR(ctx->build_batch_matmul_op_option(
      builder, op, &adj_x, &adj_y, &asymmetric_quantize_input));
  return out;
}

Expected<LiteRtTensor> BuildConcat(const LiteRtCompilerContext* ctx,
                                   LiteRtBuilder builder, LiteRtTensor in0,
                                   LiteRtTensor in1, int32_t axis,
                                   LiteRtTensor like,
                                   const Dims4Array& out_dims,
                                   absl::string_view tag) {
  if (!LITERT_ABI_HAS_API(ctx, /*req_major=*/1,
                          build_concatenation_op_option)) {
    return Unexpected(kLiteRtStatusErrorWrongVersion);
  }
  LITERT_ASSIGN_OR_RETURN(auto out, NewLike(ctx, builder, like, out_dims, tag));
  LITERT_ASSIGN_OR_RETURN(
      auto op,
      BuildOp(ctx, builder, kLiteRtOpCodeTflConcatenation, {in0, in1}, {out}));
  uint32_t fused_activation = 0;
  LITERT_RETURN_IF_ERROR(ctx->build_concatenation_op_option(
      builder, op, &fused_activation, &axis));
  return out;
}

Expected<LiteRtTensor> BuildAdd(const LiteRtCompilerContext* ctx,
                                LiteRtBuilder builder, LiteRtTensor lhs,
                                LiteRtTensor rhs, LiteRtTensor like,
                                const Dims4Array& out_dims,
                                absl::string_view tag) {
  if (!LITERT_ABI_HAS_API(ctx, /*req_major=*/1, build_add_op_option)) {
    return Unexpected(kLiteRtStatusErrorWrongVersion);
  }
  LITERT_ASSIGN_OR_RETURN(auto out, NewLike(ctx, builder, like, out_dims, tag));
  LITERT_ASSIGN_OR_RETURN(
      auto op, BuildOp(ctx, builder, kLiteRtOpCodeTflAdd, {lhs, rhs}, {out}));
  uint32_t fused_activation = 0;
  LITERT_RETURN_IF_ERROR(
      ctx->build_add_op_option(builder, op, &fused_activation));
  return out;
}

Expected<LiteRtTensor> BuildSlice(const LiteRtCompilerContext* ctx,
                                  LiteRtBuilder builder, LiteRtTensor input,
                                  const Dims4Array& begin,
                                  const Dims4Array& size, LiteRtTensor like,
                                  absl::string_view tag) {
  LITERT_ASSIGN_OR_RETURN(auto out, NewLike(ctx, builder, like, size, tag));
  LITERT_ASSIGN_OR_RETURN(auto begin_t, ConstI32(ctx, builder, begin));
  LITERT_ASSIGN_OR_RETURN(auto size_t, ConstI32(ctx, builder, size));
  LITERT_RETURN_IF_ERROR(BuildOp(ctx, builder, kLiteRtOpCodeTflSlice,
                                 {input, begin_t, size_t}, {out}));
  return out;
}

struct BatchMatmulOpts {
  bool adj_x = false;
  bool adj_y = false;
  bool asymmetric_quantize_input = false;
};

std::optional<BatchMatmulOpts> GetAdjYBatchMatmulOptions(
    const LiteRtCompilerContext* ctx, LiteRtOp op) {
  LiteRtOpCode code = kLiteRtOpCodeTflCustom;
  if (ctx->get_op_code(op, &code) != kLiteRtStatusOk ||
      code != kLiteRtOpCodeTflBatchMatmul || !HasArity(ctx, op, 2, 1)) {
    return std::nullopt;
  }
  BatchMatmulOpts opts;
  if (ctx->get_batch_matmul_adj_x_option(op, &opts.adj_x) != kLiteRtStatusOk ||
      ctx->get_batch_matmul_adj_y_option(op, &opts.adj_y) != kLiteRtStatusOk ||
      ctx->get_batch_matmul_asymmetric_quantize_input_option(
          op, &opts.asymmetric_quantize_input) != kLiteRtStatusOk ||
      opts.adj_x || !opts.adj_y) {
    return std::nullopt;
  }
  return opts;
}

// Matched pair of single-use `adj_y=true` BatchMatmul ops feeding a binary op.
struct AdjYBmmPair {
  LiteRtTensor out0;
  LiteRtTensor out1;
  LiteRtTensor combined;
  LiteRtOp bmm0;
  LiteRtOp bmm1;
  BatchMatmulOpts bmm0_opts;
  BatchMatmulOpts bmm1_opts;
};

// Validates that `root` is a 2-input, 1-output op fed by two distinct
// single-use, non-subgraph-output `BatchMatmul(..., adj_x=false, adj_y=true)`
// ops.
std::optional<AdjYBmmPair> MatchAdjYBmmPair(const LiteRtCompilerContext* ctx,
                                            LiteRtOp root) {
  if (!HasArity(ctx, root, 2, 1)) {
    return std::nullopt;
  }
  LiteRtTensor out0 = OpInput(ctx, root, 0);
  LiteRtTensor out1 = OpInput(ctx, root, 1);
  LiteRtTensor combined = OpOutput(ctx, root, 0);
  if (out0 == nullptr || out1 == nullptr || combined == nullptr ||
      out0 == out1 || !HasSingleUse(ctx, out0) || !HasSingleUse(ctx, out1) ||
      IsSubgraphOutput(ctx, out0) || IsSubgraphOutput(ctx, out1)) {
    return std::nullopt;
  }
  LiteRtOp bmm0 = GetDefiningOp(ctx, out0);
  LiteRtOp bmm1 = GetDefiningOp(ctx, out1);
  if (bmm0 == nullptr || bmm1 == nullptr || bmm0 == bmm1) {
    return std::nullopt;
  }
  auto bmm0_opts = GetAdjYBatchMatmulOptions(ctx, bmm0);
  auto bmm1_opts = GetAdjYBatchMatmulOptions(ctx, bmm1);
  if (!bmm0_opts || !bmm1_opts) {
    return std::nullopt;
  }
  return AdjYBmmPair{out0, out1, combined, bmm0, bmm1, *bmm0_opts, *bmm1_opts};
}

// Matches and rewrites the QK section of canonical split-cache attention:
//   logits0 = BatchMatmul(q [1,BK,GT,H], k_past [1,BK,S,H], adj_y=true)
//   logits1 = BatchMatmul(q [1,BK,GT,H], k_slice [1,BK,T,H], adj_y=true)
//   logits  = Concat(logits0, logits1, axis=3)
LiteRtStatus MatchAndRewriteQK(const LiteRtCompilerContext* ctx,
                               LiteRtBuilder builder, LiteRtOp concat_op,
                               RewriteScope scope) {
  int32_t axis = 0;
  uint32_t fused_activation = 0;
  if (ctx->get_concatenation_axis_option(concat_op, &axis) != kLiteRtStatusOk ||
      ctx->get_concatenation_fused_activation_option(
          concat_op, &fused_activation) != kLiteRtStatusOk ||
      fused_activation != 0 || (axis != 3 && axis != -1)) {
    return kLiteRtStatusPatternNoMatch;
  }
  auto pair = MatchAdjYBmmPair(ctx, concat_op);
  if (!pair) {
    return kLiteRtStatusPatternNoMatch;
  }

  LiteRtTensor q = OpInput(ctx, pair->bmm0, 0);
  if (q == nullptr || q != OpInput(ctx, pair->bmm1, 0)) {
    return kLiteRtStatusPatternNoMatch;
  }
  LiteRtTensor k_past = OpInput(ctx, pair->bmm0, 1);
  LiteRtTensor k_slice = OpInput(ctx, pair->bmm1, 1);

  const auto q_dims = Dims4(ctx, q);
  const auto k_past_dims = Dims4(ctx, k_past);
  const auto k_slice_dims = Dims4(ctx, k_slice);
  const auto logits0_dims = Dims4(ctx, pair->out0);
  const auto logits1_dims = Dims4(ctx, pair->out1);
  const auto logits_dims = Dims4(ctx, pair->combined);
  if (!q_dims || !k_past_dims || !k_slice_dims || !logits0_dims ||
      !logits1_dims || !logits_dims) {
    return kLiteRtStatusPatternNoMatch;
  }

  const int32_t b = (*q_dims)[0];
  const int32_t bk = (*q_dims)[1];
  const int32_t gt = (*q_dims)[2];
  const int32_t h = (*q_dims)[3];
  const int32_t s = (*k_past_dims)[2];
  const int32_t t = (*k_slice_dims)[2];
  if (b != 1 || bk < 1 || gt < 1 || h < 1 || s < 1 || t < 1 ||
      s > std::numeric_limits<int32_t>::max() - t) {
    return kLiteRtStatusPatternNoMatch;
  }
  if (*k_past_dims != Dims4Array{1, bk, s, h} ||
      *k_slice_dims != Dims4Array{1, bk, t, h} ||
      *logits0_dims != Dims4Array{1, bk, gt, s} ||
      *logits1_dims != Dims4Array{1, bk, gt, t} ||
      *logits_dims != Dims4Array{1, bk, gt, s + t}) {
    return kLiteRtStatusPatternNoMatch;
  }
  if (!ShouldRewriteToTransposed(scope, bk, t, s)) {
    return kLiteRtStatusPatternNoMatch;
  }
  if (!AreSupportedBmmTypes(ctx, q, k_past, pair->out0) ||
      !AreSupportedBmmTypes(ctx, q, k_slice, pair->out1) ||
      !MatchesDomain(ctx, pair->combined, IsFloat32(ctx, q))) {
    return kLiteRtStatusPatternNoMatch;
  }

  // Build transposed QK:
  //   transposed_q       [1, BK, H, GT]   = Transpose(q, [0, 1, 3, 2])
  //   transposed_logits0 [1, BK, S, GT]   = BMM(k_past, transposed_q, F, F)
  //   transposed_logits1 [1, BK, T, GT]   = BMM(k_slice, transposed_q, F, F)
  //   transposed_logits  [1, BK, S+T, GT] = Concat(transposed_logits0,
  //                                                transposed_logits1, axis=2)
  //   logits             [1, BK, GT, S+T] = Transpose(transposed_logits,
  //                                                   [0, 1, 3, 2])
  LITERT_ASSIGN_OR_RETURN(
      auto transposed_q,
      BuildTranspose(ctx, builder, q, q, kSwapLastTwoPerm, {1, bk, h, gt},
                     "transposed_q"));
  LITERT_ASSIGN_OR_RETURN(
      auto transposed_logits0,
      BuildBatchMatmul(ctx, builder, k_past, transposed_q, pair->out0,
                       {1, bk, s, gt},
                       pair->bmm0_opts.asymmetric_quantize_input,
                       /*adj_y=*/false, "transposed_logits_past"));
  LITERT_ASSIGN_OR_RETURN(
      auto transposed_logits1,
      BuildBatchMatmul(ctx, builder, k_slice, transposed_q, pair->out1,
                       {1, bk, t, gt},
                       pair->bmm1_opts.asymmetric_quantize_input,
                       /*adj_y=*/false, "transposed_logits_slice"));
  LITERT_ASSIGN_OR_RETURN(
      auto transposed_logits,
      BuildConcat(ctx, builder, transposed_logits0, transposed_logits1,
                  /*axis=*/2, pair->combined, {1, bk, s + t, gt},
                  "transposed_logits"));
  LITERT_RETURN_IF_ERROR(BuildTransposeInto(
      ctx, builder, transposed_logits, kSwapLastTwoPerm, pair->combined));

  LITERT_RETURN_IF_ERROR(EraseOp(ctx, builder, pair->bmm0));
  LITERT_RETURN_IF_ERROR(EraseOp(ctx, builder, pair->bmm1));
  LITERT_RETURN_IF_ERROR(EraseOp(ctx, builder, concat_op));
  return kLiteRtStatusOk;
}

struct PvBranch {
  LiteRtTensor probs;
  LiteRtTensor v;
  LiteRtTensor encoded;
  bool asymmetric_quantize_input;
  int32_t len;
};

struct SharedProbsSlices {
  LiteRtTensor probs;
  LiteRtOp slice0;
  LiteRtOp slice1;
  bool swapped;
};

// Matches canonical contiguous `SLICE` ops on a shared `probs` tensor
// `[1, BK, GT, S+T]` (`[0:s]` and `[s:s+t]`), resolving `Add` operand order
// even when `s == t`. Dynamic, missing-weight, or non-contiguous slices return
// `std::nullopt` so callers fall back to transposing each branch individually.
std::optional<SharedProbsSlices> MatchSharedProbsSlices(
    const LiteRtCompilerContext* ctx, const PvBranch& branch0,
    const PvBranch& branch1, int32_t bk, int32_t gt) {
  LiteRtOp slice0 = GetDefiningOp(ctx, branch0.probs);
  LiteRtOp slice1 = GetDefiningOp(ctx, branch1.probs);
  if (!HasSingleUse(ctx, branch0.probs) || !HasSingleUse(ctx, branch1.probs) ||
      IsSubgraphOutput(ctx, branch0.probs) ||
      IsSubgraphOutput(ctx, branch1.probs) || slice0 == nullptr ||
      slice1 == nullptr || slice0 == slice1) {
    return std::nullopt;
  }
  LiteRtOpCode code0 = kLiteRtOpCodeTflCustom;
  LiteRtOpCode code1 = kLiteRtOpCodeTflCustom;
  if (ctx->get_op_code(slice0, &code0) != kLiteRtStatusOk ||
      ctx->get_op_code(slice1, &code1) != kLiteRtStatusOk ||
      code0 != kLiteRtOpCodeTflSlice || code1 != kLiteRtOpCodeTflSlice ||
      !HasArity(ctx, slice0, 3, 1) || !HasArity(ctx, slice1, 3, 1) ||
      branch0.len > std::numeric_limits<int32_t>::max() - branch1.len) {
    return std::nullopt;
  }
  LiteRtTensor probs = OpInput(ctx, slice0, 0);
  if (probs == nullptr || probs != OpInput(ctx, slice1, 0)) {
    return std::nullopt;
  }
  const auto probs_dims = Dims4(ctx, probs);
  if (!probs_dims ||
      *probs_dims != Dims4Array{1, bk, gt, branch0.len + branch1.len} ||
      (!IsFloat32(ctx, probs) && !IsQuantizedInt(ctx, probs)) ||
      !SameQuantParams(ctx, probs, branch0.probs) ||
      !SameQuantParams(ctx, probs, branch1.probs)) {
    return std::nullopt;
  }
  auto begin0 = ReadConstInt32Vec4(ctx, OpInput(ctx, slice0, 1));
  auto size0 = ReadConstInt32Vec4(ctx, OpInput(ctx, slice0, 2));
  auto begin1 = ReadConstInt32Vec4(ctx, OpInput(ctx, slice1, 1));
  auto size1 = ReadConstInt32Vec4(ctx, OpInput(ctx, slice1, 2));
  if (!begin0 || !size0 || !begin1 || !size1) {
    return std::nullopt;
  }
  auto matches_order = [&](const Dims4Array& past_begin,
                           const Dims4Array& past_size, int32_t past_len,
                           const Dims4Array& slice_begin,
                           const Dims4Array& slice_size, int32_t slice_len) {
    return past_begin == Dims4Array{0, 0, 0, 0} &&
           past_size == Dims4Array{1, bk, gt, past_len} &&
           slice_begin == Dims4Array{0, 0, 0, past_len} &&
           slice_size == Dims4Array{1, bk, gt, slice_len};
  };
  if (matches_order(*begin0, *size0, branch0.len, *begin1, *size1,
                    branch1.len)) {
    return SharedProbsSlices{probs, slice0, slice1, /*swapped=*/false};
  }
  if (matches_order(*begin1, *size1, branch1.len, *begin0, *size0,
                    branch0.len)) {
    return SharedProbsSlices{probs, slice0, slice1, /*swapped=*/true};
  }
  return std::nullopt;
}

Expected<void> EmitTransposedPV(
    const LiteRtCompilerContext* ctx, LiteRtBuilder builder,
    const PvBranch& past, const PvBranch& slice, LiteRtTensor encoded,
    const std::optional<SharedProbsSlices>& shared_slices, int32_t bk,
    int32_t gt, int32_t h) {
  const int32_t s = past.len;
  const int32_t t = slice.len;
  LiteRtTensor transposed_probs_past = nullptr;
  LiteRtTensor transposed_probs_slice = nullptr;
  if (shared_slices) {
    LITERT_ASSIGN_OR_RETURN(
        auto transposed_probs,
        BuildTranspose(ctx, builder, shared_slices->probs, shared_slices->probs,
                       kSwapLastTwoPerm, {1, bk, s + t, gt},
                       "transposed_probs"));
    LITERT_ASSIGN_OR_RETURN(
        transposed_probs_past,
        BuildSlice(ctx, builder, transposed_probs, {0, 0, 0, 0}, {1, bk, s, gt},
                   past.probs, "transposed_probs_past"));
    LITERT_ASSIGN_OR_RETURN(
        transposed_probs_slice,
        BuildSlice(ctx, builder, transposed_probs, {0, 0, s, 0}, {1, bk, t, gt},
                   slice.probs, "transposed_probs_slice"));
    LITERT_RETURN_IF_ERROR(EraseOp(ctx, builder, shared_slices->slice0));
    LITERT_RETURN_IF_ERROR(EraseOp(ctx, builder, shared_slices->slice1));
  } else {
    LITERT_ASSIGN_OR_RETURN(
        transposed_probs_past,
        BuildTranspose(ctx, builder, past.probs, past.probs, kSwapLastTwoPerm,
                       {1, bk, s, gt}, "transposed_probs_past"));
    LITERT_ASSIGN_OR_RETURN(
        transposed_probs_slice,
        BuildTranspose(ctx, builder, slice.probs, slice.probs, kSwapLastTwoPerm,
                       {1, bk, t, gt}, "transposed_probs_slice"));
  }

  // Build transposed PV:
  //   transposed_encoded0 [1, BK, H, GT] = BMM(past.v, transposed_probs_past)
  //   transposed_encoded1 [1, BK, H, GT] = BMM(slice.v, transposed_probs_slice)
  //   transposed_encoded  [1, BK, H, GT] = Add(transposed_encoded0,
  //                                            transposed_encoded1)
  //   encoded             [1, BK, GT, H] = Transpose(transposed_encoded,
  //                                                  [0, 1, 3, 2])
  LITERT_ASSIGN_OR_RETURN(
      auto transposed_encoded0,
      BuildBatchMatmul(ctx, builder, past.v, transposed_probs_past,
                       past.encoded, {1, bk, h, gt},
                       past.asymmetric_quantize_input, /*adj_y=*/false,
                       "transposed_encoded_past"));
  LITERT_ASSIGN_OR_RETURN(
      auto transposed_encoded1,
      BuildBatchMatmul(ctx, builder, slice.v, transposed_probs_slice,
                       slice.encoded, {1, bk, h, gt},
                       slice.asymmetric_quantize_input, /*adj_y=*/false,
                       "transposed_encoded_slice"));
  LITERT_ASSIGN_OR_RETURN(
      auto transposed_encoded,
      BuildAdd(ctx, builder, transposed_encoded0, transposed_encoded1, encoded,
               {1, bk, h, gt}, "transposed_encoded"));
  LITERT_RETURN_IF_ERROR(BuildTransposeInto(ctx, builder, transposed_encoded,
                                            kSwapLastTwoPerm, encoded));
  return {};
}

// Matches and rewrites the PV section of canonical split-cache attention:
//   encoded0 = BatchMatmul(probs0 [1,BK,GT,S], v_past [1,BK,H,S], adj_y=true)
//   encoded1 = BatchMatmul(probs1 [1,BK,GT,T], v_slice [1,BK,H,T], adj_y=true)
//   encoded  = Add(encoded0, encoded1)  (or Add(encoded1, encoded0))
LiteRtStatus MatchAndRewritePV(const LiteRtCompilerContext* ctx,
                               LiteRtBuilder builder, LiteRtOp add_op,
                               RewriteScope scope) {
  uint32_t fused_activation = 0;
  if (ctx->get_add_fused_activation_option(add_op, &fused_activation) !=
          kLiteRtStatusOk ||
      fused_activation != 0) {
    return kLiteRtStatusPatternNoMatch;
  }
  auto pair = MatchAdjYBmmPair(ctx, add_op);
  if (!pair) {
    return kLiteRtStatusPatternNoMatch;
  }

  LiteRtTensor probs0 = OpInput(ctx, pair->bmm0, 0);
  LiteRtTensor v0 = OpInput(ctx, pair->bmm0, 1);
  LiteRtTensor probs1 = OpInput(ctx, pair->bmm1, 0);
  LiteRtTensor v1 = OpInput(ctx, pair->bmm1, 1);

  const auto probs0_dims = Dims4(ctx, probs0);
  const auto v0_dims = Dims4(ctx, v0);
  const auto probs1_dims = Dims4(ctx, probs1);
  const auto v1_dims = Dims4(ctx, v1);
  const auto encoded0_dims = Dims4(ctx, pair->out0);
  const auto encoded1_dims = Dims4(ctx, pair->out1);
  const auto encoded_dims = Dims4(ctx, pair->combined);
  if (!probs0_dims || !v0_dims || !probs1_dims || !v1_dims || !encoded0_dims ||
      !encoded1_dims || !encoded_dims) {
    return kLiteRtStatusPatternNoMatch;
  }

  const int32_t b = (*probs0_dims)[0];
  const int32_t bk = (*probs0_dims)[1];
  const int32_t gt = (*probs0_dims)[2];
  const int32_t d0 = (*probs0_dims)[3];
  const int32_t h = (*v0_dims)[2];
  const int32_t d1 = (*probs1_dims)[3];
  if (b != 1 || bk < 1 || gt < 1 || h < 1 || d0 < 1 || d1 < 1) {
    return kLiteRtStatusPatternNoMatch;
  }
  const Dims4Array encoded_shape{1, bk, gt, h};
  if (*v0_dims != Dims4Array{1, bk, h, d0} ||
      *probs1_dims != Dims4Array{1, bk, gt, d1} ||
      *v1_dims != Dims4Array{1, bk, h, d1} ||
      *encoded0_dims != encoded_shape || *encoded1_dims != encoded_shape ||
      *encoded_dims != encoded_shape) {
    return kLiteRtStatusPatternNoMatch;
  }
  if (!AreSupportedBmmTypes(ctx, probs0, v0, pair->out0) ||
      !AreSupportedBmmTypes(ctx, probs1, v1, pair->out1) ||
      IsFloat32(ctx, probs0) != IsFloat32(ctx, probs1) ||
      !MatchesDomain(ctx, pair->combined, IsFloat32(ctx, probs0))) {
    return kLiteRtStatusPatternNoMatch;
  }

  PvBranch branch0{probs0, v0, pair->out0,
                   pair->bmm0_opts.asymmetric_quantize_input, d0};
  PvBranch branch1{probs1, v1, pair->out1,
                   pair->bmm1_opts.asymmetric_quantize_input, d1};
  auto shared_slices = MatchSharedProbsSlices(ctx, branch0, branch1, bk, gt);
  // In adaptive mode, require shared contiguous slices so `past` (`S`) vs
  // `slice` (`T`) is unambiguous even when `Add` operands are reversed.
  if (scope == RewriteScope::kAdaptive && !shared_slices) {
    return kLiteRtStatusPatternNoMatch;
  }
  const PvBranch& past =
      (shared_slices && shared_slices->swapped) ? branch1 : branch0;
  const PvBranch& slice =
      (shared_slices && shared_slices->swapped) ? branch0 : branch1;
  if (!ShouldRewriteToTransposed(scope, bk, slice.len, past.len)) {
    return kLiteRtStatusPatternNoMatch;
  }

  LITERT_RETURN_IF_ERROR(EmitTransposedPV(ctx, builder, past, slice,
                                          pair->combined, shared_slices, bk, gt,
                                          h));
  LITERT_RETURN_IF_ERROR(EraseOp(ctx, builder, pair->bmm0));
  LITERT_RETURN_IF_ERROR(EraseOp(ctx, builder, pair->bmm1));
  LITERT_RETURN_IF_ERROR(EraseOp(ctx, builder, add_op));
  return kLiteRtStatusOk;
}

LiteRtStatus RewriteSplitCacheAttention(const LiteRtCompilerContext* context,
                                        LiteRtBuilder builder, LiteRtOp op,
                                        RewriteScope scope) {
  if (!context || !builder || !op) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LiteRtOpCode code = kLiteRtOpCodeTflCustom;
  if (context->get_op_code(op, &code) != kLiteRtStatusOk) {
    return kLiteRtStatusPatternNoMatch;
  }
  if (code == kLiteRtOpCodeTflConcatenation) {
    return MatchAndRewriteQK(context, builder, op, scope);
  }
  if (code == kLiteRtOpCodeTflAdd) {
    return MatchAndRewritePV(context, builder, op, scope);
  }
  return kLiteRtStatusPatternNoMatch;
}

}  // namespace

namespace litert::internal {

LiteRtStatus SplitCacheAttentionAdaptiveTransformation(
    const LiteRtCompilerContext* context, LiteRtBuilder builder, LiteRtOp op) {
  return RewriteSplitCacheAttention(context, builder, op,
                                    RewriteScope::kAdaptive);
}

LiteRtStatus SplitCacheAttentionTransposedTransformation(
    const LiteRtCompilerContext* context, LiteRtBuilder builder, LiteRtOp op) {
  return RewriteSplitCacheAttention(context, builder, op, RewriteScope::kAll);
}

}  // namespace litert::internal
